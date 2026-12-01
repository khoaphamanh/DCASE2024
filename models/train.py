"""Training and evaluation of the BEATs anomaly detector.

BEATs is fine-tuned to classify machine attributes on the SMOTE-balanced
training data. A test clip is scored by the k-NN cosine distance to the
training clips of its predicted attribute class.
"""

import os
from datetime import datetime

import matplotlib.pyplot as plt
import neptune
import numpy as np
import seaborn as sns
import torch
from neptune.utils import stringify_unsupported
from scipy.stats import hmean
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from data.preprocessing import DataPreprocessing
from models.beats.beats_custom import BEATsCustom
from models.download_models import PRETRAINED_DIR, download_beats
from models.loss import AdaCosLoss, ArcFaceLoss

# id groups used for the logged accuracies
TYPE_LABELS_TRAIN = ["train_source_normal", "train_target_normal"]
TYPE_LABELS_TEST = ["test_source_normal", "test_target_normal", "test_source_anomaly", "test_target_anomaly"]
TYPE_LABELS_SMOTE = ["SmoteAttributeKNN"]  # SMOTE data has no ids, one group only

MIN_ACCURACY_KNN = 0.9  # minimum attribute accuracy before the k-NN detector is fitted
SMALL_VRAM_GB = 23  # GPUs below this use smaller batches with more accumulation


class AnomalyDetection(DataPreprocessing):
    """Fine-tune BEATs on attribute classification and detect anomalies with k-NN.

    Args:
        data_name (str): Name of the dataset folder, e.g. ``"develop"``.
        seed (int): Seed for ``numpy``, ``random`` and ``torch``.
        data_root (str, optional): Directory that holds the dataset folder.
        pretrained_dir (str, optional): Directory for the BEATs checkpoint and
            the trained models. Defaults to ``models/pretrained_models``.
    """

    def __init__(self, data_name, seed, data_root=None, pretrained_dir=None):
        super().__init__(data_name, seed, data_root)
        torch.manual_seed(seed)

        # BEATs checkpoint, downloaded on first use
        self.path_pretrained_models_directory = pretrained_dir or PRETRAINED_DIR
        self.path_beat_iter3_state_dict = download_beats(self.path_pretrained_models_directory)

        # device information
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            self.gpu_name = torch.cuda.get_device_name(0)
            self.n_gpus = torch.cuda.device_count()
            self.vram = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
        else:
            self.gpu_name, self.n_gpus, self.vram = None, 0, None

    @property
    def small_gpu(self):
        """``True`` if the GPU has less than ``SMALL_VRAM_GB`` of memory."""
        return self.vram is not None and self.vram < SMALL_VRAM_GB

    def load_model(self, input_size=None, emb_size=None):
        """Build :class:`BEATsCustom` from the pretrained BEATs checkpoint.

        Args:
            input_size (int, optional): Clip length in seconds. Defaults to ``clip_seconds``.
            emb_size (int, optional): Embedding size, see :class:`BEATsCustom`.
        """
        return BEATsCustom(
            path_state_dict=self.path_beat_iter3_state_dict,
            input_size=input_size or self.clip_seconds,
            emb_size=emb_size,
        )

    def load_loss(self, loss_type, emb_size, margin=None, scale=None):
        """Build the classification loss.

        Args:
            loss_type (str): ``"adacos"`` or ``"arcface"``.
            emb_size (int): Embedding size.
            margin (float, optional): ArcFace margin, defaults to 0.5.
            scale (float, optional): ArcFace scale, defaults to 64.

        Returns:
            AdaCosLoss | ArcFaceLoss: The loss module.
        """
        num_classes = self.num_classes_attribute()
        if loss_type == "adacos":
            return AdaCosLoss(num_classes=num_classes, emb_size=emb_size)
        if loss_type == "arcface":
            return ArcFaceLoss(
                num_classes=num_classes,
                emb_size=emb_size,
                margin=0.5 if margin is None else margin,
                scale=64 if scale is None else scale,
            )
        raise ValueError(f"loss_type must be 'adacos' or 'arcface', got {loss_type!r}")

    def load_dataset_tensor(self, k_smote=5):
        """Return the SMOTE, train and test data as tensor datasets.

        SMOTE labels have shape ``(n,)``; train and test labels have shape
        ``(n, 3)`` with ``[id, attribute, condition]``.

        Args:
            k_smote (int): Number of SMOTE neighbours.

        Returns:
            tuple[TensorDataset, TensorDataset, TensorDataset]: SMOTE, train and test data.
        """
        smote_data, smote_label = self.smote(k_smote=k_smote)
        train_data, train_label, test_data, test_label = self.load_data_raw()

        def to_dataset(x, y):
            x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
            return TensorDataset(x, torch.from_numpy(y.astype(np.int64)))

        return (
            to_dataset(smote_data, smote_label),
            to_dataset(train_data, train_label),
            to_dataset(test_data, test_label),
        )

    @staticmethod
    def data_loader(dataset, batch_size, num_instances=None):
        """Wrap a dataset in a data loader.

        Args:
            dataset (TensorDataset): Data and labels.
            batch_size (int): Batch size.
            num_instances (int, optional): If given, draw this many samples with
                replacement so that every class is equally likely (labels must
                be 1-D). Otherwise iterate the dataset in order.

        Returns:
            DataLoader: The data loader.
        """
        if num_instances is None:
            return DataLoader(dataset=dataset, batch_size=batch_size, shuffle=False)

        label = dataset.tensors[1]
        instance_weight = 1.0 / torch.bincount(label)[label]
        sampler = WeightedRandomSampler(weights=instance_weight, num_samples=num_instances)
        return DataLoader(dataset=dataset, sampler=sampler, batch_size=batch_size)

    @staticmethod
    def model_name(hyperparameters):
        """Return the checkpoint name ``<key>_<value>-...-<date>-<time>.pth``."""
        parts = [f"{k}_{v}" for k, v in hyperparameters.items()]
        parts.append(datetime.now().strftime("%Y_%m_%d-%H_%M_%S"))
        return "-".join(parts) + ".pth"

    def anomaly_detection(
        self,
        project,
        k_smote,
        batch_size,
        num_instances,
        loss_type,
        learning_rate,
        step_warmup,
        step_accumulation,
        k_neighbors,
        margin=None,
        scale=None,
        emb_size=None,
        api_token=None,
        neptune_mode="async",
        eval_every=50,
    ):
        """Train the model, log to Neptune and save the checkpoint.

        On GPUs with less than ``SMALL_VRAM_GB`` the batch size is set to 8,
        gradient accumulation to 32 and warm-up to 480 batches.

        Args:
            project (str): Neptune project, e.g. ``"workspace/project"``.
            k_smote (int): Number of SMOTE neighbours.
            batch_size (int): Batch size.
            num_instances (int): Number of training samples drawn in total.
            loss_type (str): ``"adacos"`` or ``"arcface"``.
            learning_rate (float): Peak learning rate of AdamW.
            step_warmup (int): Length of each linear warm-up cycle, in batches.
            step_accumulation (int): Batches per optimizer step.
            k_neighbors (int): Neighbours of the k-NN detector (itself included in training).
            margin (float, optional): ArcFace margin.
            scale (float, optional): ArcFace scale.
            emb_size (int, optional): Embedding size, defaults to the pooled size.
            api_token (str, optional): Neptune API token, defaults to ``$NEPTUNE_API_TOKEN``.
            neptune_mode (str): Neptune mode, e.g. ``"async"``, ``"offline"`` or ``"debug"``.
            eval_every (int): Evaluate every ``eval_every`` optimizer steps.

        Returns:
            str: File name of the saved checkpoint in ``path_pretrained_models_directory``.
        """
        if self.small_gpu:
            step_warmup, batch_size, step_accumulation = 480, 8, 32

        run = neptune.init_run(project=project, api_token=api_token, mode=neptune_mode)

        # data
        dataset_smote, dataset_train, dataset_test = self.load_dataset_tensor(k_smote=k_smote)
        dataloader_smote_uniform = self.data_loader(dataset_smote, batch_size, num_instances)
        dataloader_smote_attribute = self.data_loader(dataset_smote, batch_size)
        dataloader_train_attribute = self.data_loader(dataset_train, batch_size)
        dataloader_test_attribute = self.data_loader(dataset_test, batch_size)

        # model
        input_size = dataset_train.tensors[0].shape[1] // self.fs
        model = self.load_model(input_size=input_size, emb_size=emb_size)
        if emb_size is None:
            emb_size = model.embedding_asp
        num_params = sum(p.numel() for p in model.parameters())
        if self.n_gpus > 1:
            model = nn.DataParallel(model)
        model = model.to(self.device)

        # loss, optimizer and scheduler
        loss = self.load_loss(loss_type, emb_size, margin=margin, scale=scale).to(self.device)
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(loss.parameters()), lr=learning_rate)

        def lr_lambda(step):
            # linear warm-up restarted every step_warmup batches, full lr at multiples
            return 1.0 if step % step_warmup == 0 else (step % step_warmup) / step_warmup

        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

        # log hyperparameters (they also form the checkpoint name) and configuration
        hyperparameters = {
            "k_smote": k_smote,
            "batch_size": batch_size,
            "num_instances": num_instances,
            "num_iterations": num_instances // (batch_size * step_accumulation),
            "learning_rate": learning_rate,
            "step_warmup": step_warmup,
            "step_accumulation": step_accumulation,
            "k_neighbors": k_neighbors,
            "emb_size": emb_size,
            "loss_type": loss_type,
        }
        if loss_type == "arcface":
            hyperparameters["margin"] = loss.margin
            hyperparameters["scale"] = loss.scale
        hyperparameters["model_name"] = self.model_name(hyperparameters)
        run["hyperparameters"] = hyperparameters
        run["configuration"] = stringify_unsupported(
            {
                "seed": self.seed,
                "num_params": num_params,
                "n_gpus": self.n_gpus,
                "device": str(self.device),
                "gpu_name": self.gpu_name,
                "vram": self.vram,
                "eval_every": eval_every,
            }
        )

        model, loss, optimizer, knn_train = self.training_loop(
            run=run,
            dataloader_smote_uniform=dataloader_smote_uniform,
            dataloader_smote_attribute=dataloader_smote_attribute,
            dataloader_train_attribute=dataloader_train_attribute,
            dataloader_test_attribute=dataloader_test_attribute,
            hyperparameters=hyperparameters,
            model=model,
            loss=loss,
            optimizer=optimizer,
            scheduler=scheduler,
            eval_every=eval_every,
        )
        self.save_pretrained_model_loss(
            model_pretrained=model,
            loss_pretrained=loss,
            optimizer=optimizer,
            knn_pretrained=knn_train,
            hyperparameters=hyperparameters,
        )
        run.stop()
        return hyperparameters["model_name"]

    def training_loop(
        self,
        run,
        dataloader_smote_uniform,
        dataloader_smote_attribute,
        dataloader_train_attribute,
        dataloader_test_attribute,
        hyperparameters,
        model,
        loss,
        optimizer,
        scheduler,
        eval_every=50,
    ):
        """Train on class-balanced SMOTE batches and evaluate periodically.

        Gradients of ``step_accumulation`` batches are summed before each
        optimizer step; the scheduler steps every batch. Every ``eval_every``
        optimizer steps :meth:`evaluate` is called.

        Args:
            run (neptune.Run): Neptune run for logging.
            dataloader_smote_uniform (DataLoader): Class-balanced training batches.
            dataloader_smote_attribute (DataLoader): SMOTE data in order.
            dataloader_train_attribute (DataLoader): Train data in order.
            dataloader_test_attribute (DataLoader): Test data in order.
            hyperparameters (dict): Needs ``step_accumulation`` and ``k_neighbors``.
            model (nn.Module): Embedding model.
            loss (AdaCosLoss | ArcFaceLoss): Classification loss.
            optimizer (torch.optim.Optimizer): Optimizer of model and loss.
            scheduler (LambdaLR): Learning rate scheduler.
            eval_every (int): Evaluate every ``eval_every`` optimizer steps.

        Returns:
            tuple: Model, loss, optimizer and the k-NN models of the last
            evaluation that reached the k-NN stage (``None`` if none did).
        """
        step_accumulation = hyperparameters["step_accumulation"]
        k_neighbors = hyperparameters["k_neighbors"]
        step_eval = step_accumulation * eval_every
        loss_total = 0.0
        knn_train = None

        model.train()
        loss.train()
        for iteration, (X, y) in enumerate(dataloader_smote_uniform):
            X, y = X.to(self.device), y.to(self.device)
            loss_batch = loss(model(X), y)
            loss_batch.backward()
            loss_total += loss_batch.item()

            # optimizer step on the gradients summed over step_accumulation batches
            if (iteration + 1) % step_accumulation == 0:
                optimizer.step()
                optimizer.zero_grad()
                run["smote_uniform/loss_smote_total"].append(loss_total / step_accumulation, step=iteration)
                loss_total = 0.0

            scheduler.step()

            if (iteration + 1) % step_eval == 0:
                knn = self.evaluate(
                    run=run,
                    iteration=iteration,
                    model=model,
                    loss=loss,
                    dataloader_smote_attribute=dataloader_smote_attribute,
                    dataloader_train_attribute=dataloader_train_attribute,
                    dataloader_test_attribute=dataloader_test_attribute,
                    k_neighbors=k_neighbors,
                )
                knn_train = knn if knn is not None else knn_train
                model.train()
                loss.train()

            run["smote_uniform/current_lr"].append(optimizer.param_groups[0]["lr"], step=iteration)

        return model, loss, optimizer, knn_train

    def evaluate(
        self,
        run,
        iteration,
        model,
        loss,
        dataloader_smote_attribute,
        dataloader_train_attribute,
        dataloader_test_attribute,
        k_neighbors,
    ):
        """Log attribute accuracies and, for an accurate model, anomaly scores.

        The k-NN detector is fitted only if every train and SMOTE accuracy is
        above ``MIN_ACCURACY_KNN``; then the decision accuracy and the
        AUC/pAUC hmean on the test data are logged.

        Args:
            run (neptune.Run): Neptune run for logging.
            iteration (int): Current training iteration, used as log step.
            model (nn.Module): Embedding model.
            loss (AdaCosLoss | ArcFaceLoss): Classification loss.
            dataloader_smote_attribute (DataLoader): SMOTE data in order.
            dataloader_train_attribute (DataLoader): Train data in order.
            dataloader_test_attribute (DataLoader): Test data in order.
            k_neighbors (int): Neighbours of the k-NN detector.

        Returns:
            list[NearestNeighbors] | None: Fitted k-NN models, or ``None`` if
            the accuracy check failed.
        """
        accuracy_train, _, _, _ = self.evaluation_mode(
            run, iteration, model, loss, dataloader_train_attribute, TYPE_LABELS_TRAIN
        )
        _, embedding_test, y_true_test, y_pred_test = self.evaluation_mode(
            run, iteration, model, loss, dataloader_test_attribute, TYPE_LABELS_TEST
        )
        if not all(acc > MIN_ACCURACY_KNN for acc in accuracy_train.values()):
            return None

        accuracy_smote, embedding_smote, _, y_pred_smote = self.evaluation_mode(
            run, iteration, model, loss, dataloader_smote_attribute, TYPE_LABELS_SMOTE
        )
        if not all(acc > MIN_ACCURACY_KNN for acc in accuracy_smote.values()):
            return None

        decision_anomaly_score_test, knn_train = self.decision_knn(
            k_neighbors=k_neighbors,
            embedding_train_array=embedding_smote,
            embedding_test_array=embedding_test,
            y_pred_train_array=y_pred_smote,
            y_pred_test_array=y_pred_test,
            y_true_test_array=y_true_test,
        )

        accuracy_decisions = self.accuracy_decision(decision_anomaly_score_test)
        for typ_l, acc in zip(TYPE_LABELS_TEST, accuracy_decisions):
            run[f"decision/accuracy_{typ_l}"].append(acc, step=iteration)

        hmean_img, hmean_total = self.auc_pauc_hmean(decision_anomaly_score_test)
        run["score/hmean"].append(hmean_total, step=iteration)
        run["score/auc_pauc_hmean"].append(hmean_img, step=iteration)
        plt.close(hmean_img)

        return knn_train

    @torch.no_grad()
    def predict(self, model, loss, dataloader):
        """Embed every sample and predict its attribute class.

        Args:
            model (nn.Module): Embedding model.
            loss (AdaCosLoss | ArcFaceLoss): Classification loss.
            dataloader (DataLoader): Data in order; labels are ``(B,)`` or ``(B, 3)``.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Embeddings ``(n, emb_size)``
            as float64, labels as stored in the dataset and predicted
            attribute labels ``(n,)``.
        """
        model.eval()
        loss.eval()

        embeddings, y_trues, y_preds = [], [], []
        for X, y in dataloader:
            embedding = model(X.to(self.device))
            y_attribute = y[:, 1] if y.ndim == 2 else y
            y_pred = loss.pred_labels(embedding=embedding, y_true=y_attribute.to(self.device))

            embeddings.append(embedding.cpu().numpy())
            y_trues.append(y.numpy())
            y_preds.append(y_pred.cpu().numpy())

        return np.concatenate(embeddings).astype(np.float64), np.concatenate(y_trues), np.concatenate(y_preds)

    def evaluation_mode(self, run, iteration, model, loss, dataloader_attribute, type_labels):
        """Predict a dataset and log its attribute accuracies and confusion matrix.

        Metrics are logged under ``<split>/...`` where ``<split>`` is the first
        word of ``type_labels[0]``.

        Args:
            run (neptune.Run): Neptune run for logging.
            iteration (int): Current training iteration, used as log step.
            model (nn.Module): Embedding model.
            loss (AdaCosLoss | ArcFaceLoss): Classification loss.
            dataloader_attribute (DataLoader): Data in order.
            type_labels (list[str]): Id groups (see :meth:`id_timeseries_analysis`)
                for train/test data, or one name for the SMOTE data.

        Returns:
            tuple: ``({type_label: accuracy}, embedding, y_true, y_pred)``.
        """
        type_data = type_labels[0].split("_")[0]
        embedding, y_true, y_pred = self.predict(model, loss, dataloader_attribute)

        if y_true.ndim == 2:  # [id, attribute, condition]: accuracy per id group
            accuracies = self.accuracy_attribute(y_true, y_pred, type_labels)
            y_attribute = y_true[:, 1]
        else:  # SMOTE: attribute only
            accuracies = [accuracy_score(y_true=y_true, y_pred=y_pred)]
            y_attribute = y_true

        accuracy_dict = dict(zip(type_labels, accuracies))
        for typ_l, acc in accuracy_dict.items():
            run[f"{type_data}/accuracy_{typ_l}"].append(acc, step=iteration)

        cm_img = self.plot_confusion_matrix(confusion_matrix(y_true=y_attribute, y_pred=y_pred), type_data)
        run[f"{type_data}/confusion_matrix"].append(cm_img, step=iteration)
        plt.close(cm_img)

        return accuracy_dict, embedding, y_true, y_pred

    def accuracy_attribute(self, y_true_array, y_pred_label_array, type_labels):
        """Return the attribute accuracy of each id group.

        Args:
            y_true_array (np.ndarray): Labels ``[id, attribute, condition]``, shape ``(n, 3)``.
            y_pred_label_array (np.ndarray): Predicted attributes, shape ``(n,)``.
            type_labels (list[str]): Id groups.

        Returns:
            list[float]: One accuracy per group.
        """
        indices = self.get_indices(y_true_array, type_labels)
        return [accuracy_score(y_true=y_true_array[idx, 1], y_pred=y_pred_label_array[idx]) for idx in indices]

    def get_indices(self, y_true_array, type_labels):
        """Return the rows of ``y_true_array`` whose id (column 0) is in each id group.

        Args:
            y_true_array (np.ndarray): Array with the clip id in column 0.
            type_labels (list[str]): Id groups.

        Returns:
            list[np.ndarray]: Row indices per group.
        """
        ids = y_true_array[:, 0]
        return [np.where(np.isin(ids, self.id_timeseries_analysis(keys=typ)))[0] for typ in type_labels]

    @staticmethod
    def plot_confusion_matrix(cm, type_data="train"):
        """Return a heat map figure of the confusion matrix ``cm``."""
        fig = plt.figure(figsize=(35, 16))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
        plt.title(f"Confusion Matrix {type_data}", fontsize=18)
        plt.xlabel("Predicted Labels", fontsize=15)
        plt.ylabel("True Labels", fontsize=15)
        return fig

    def decision_knn(
        self,
        k_neighbors,
        embedding_train_array,
        embedding_test_array,
        y_pred_train_array,
        y_pred_test_array,
        y_true_test_array,
        threshold=3,
    ):
        """Score and classify every test clip as normal or anomaly with k-NN.

        For each attribute class a k-NN model (cosine distance) is fitted on
        the training embeddings predicted as that class. A training clip's
        distance is its mean distance to the ``k_neighbors - 1`` nearest other
        clips; these distances are standardised per class. A test clip is
        compared with the k-NN of its predicted class, the farthest of its
        ``k_neighbors`` distances is dropped so it also uses
        ``k_neighbors - 1`` neighbours, and the standardised mean distance is
        its anomaly score. Scores of at least ``threshold`` are anomalies.

        Args:
            k_neighbors (int): Neighbours per k-NN query.
            embedding_train_array (np.ndarray): Training embeddings, shape ``(n_train, emb_size)``.
            embedding_test_array (np.ndarray): Test embeddings, shape ``(n_test, emb_size)``.
            y_pred_train_array (np.ndarray): Predicted training attributes, shape ``(n_train,)``.
            y_pred_test_array (np.ndarray): Predicted test attributes, shape ``(n_test,)``.
            y_true_test_array (np.ndarray): Test labels ``[id, attribute, condition]``.
            threshold (float): Anomaly threshold on the standardised score.

        Returns:
            tuple[np.ndarray, list[NearestNeighbors]]: Rows
            ``[id, decision, anomaly_score]`` for every test id, and the k-NN
            model of each class.
        """
        knn_train, scaler_train = [], []
        for label in range(self.num_classes_attribute()):
            embedding = embedding_train_array[y_pred_train_array == label]
            knn = NearestNeighbors(n_neighbors=k_neighbors, metric="cosine").fit(embedding)

            # the nearest neighbour of a training clip is itself, skip it
            distance = knn.kneighbors(embedding)[0][:, 1:].mean(axis=1)
            knn_train.append(knn)
            scaler_train.append(StandardScaler().fit(distance.reshape(-1, 1)))

        decision_anomaly_score_test = []
        for id_ts in self.id_timeseries_analysis(keys="test"):
            index = np.where(y_true_test_array[:, 0] == id_ts)[0]
            label_pred = int(y_pred_test_array[index][0])

            # distances are sorted, drop the farthest one
            distance = knn_train[label_pred].kneighbors(embedding_test_array[index])[0]
            distance = distance[:, :-1].mean(axis=1)

            score = scaler_train[label_pred].transform(distance.reshape(-1, 1))[0, 0]
            decision_anomaly_score_test.append([id_ts, int(score >= threshold), score])

        return np.array(decision_anomaly_score_test), knn_train

    def true_test_condition_array(self):
        """Return rows ``[id, condition]`` for every test clip (0 normal, 1 anomaly)."""
        condition = self.timeseries_information()["Condition"].to_numpy()
        return np.array([[id_ts, condition[id_ts]] for id_ts in self.id_timeseries_analysis(keys="test")])

    def accuracy_decision(self, decision_anomaly_score_test):
        """Return the normal/anomaly decision accuracy of each group in ``TYPE_LABELS_TEST``.

        Args:
            decision_anomaly_score_test (np.ndarray): Output of :meth:`decision_knn`.

        Returns:
            list[float]: One accuracy per group.
        """
        y_true_test_condition_array = self.true_test_condition_array()
        indices = self.get_indices(y_true_test_condition_array, TYPE_LABELS_TEST)
        return [
            accuracy_score(y_true=y_true_test_condition_array[idx, 1], y_pred=decision_anomaly_score_test[idx, 1])
            for idx in indices
        ]

    def auc_pauc_hmean(self, decision_anomaly_score_test, max_fpr=0.1):
        """Plot ROC curves and compute the harmonic mean of AUC and pAUC.

        AUC and pAUC (FPR up to ``max_fpr``) are computed for every
        machine/domain group and pAUC also for every machine. ``hmean_1``
        combines the machine/domain AUCs and pAUCs, ``hmean_2`` the
        machine/domain AUCs with the per-machine pAUCs.

        Args:
            decision_anomaly_score_test (np.ndarray): Output of :meth:`decision_knn`.
            max_fpr (float): Upper FPR limit of the pAUC.

        Returns:
            tuple[matplotlib.figure.Figure, float]: ROC figure (``hmean_1`` and
            ``hmean_2`` in its title) and ``hmean_1``.
        """
        y_true_test_condition_array = self.true_test_condition_array()
        indices = self.get_indices(y_true_test_condition_array, self.type_labels_hmean)

        n_cols = len(self.machines)
        n_rows = -(-len(self.type_labels_hmean) // n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(25, 20))

        auc_test, pauc_test_1, pauc_test_2 = [], [], []
        for ax, test_machine_domain, idx in zip(axes.flatten(), self.type_labels_hmean, indices):
            y_true = y_true_test_condition_array[idx, 1]
            y_pred = decision_anomaly_score_test[idx, 1]
            y_score = decision_anomaly_score_test[idx, 2]

            fpr, tpr, _ = roc_curve(y_true=y_true, y_score=y_score)
            auc = roc_auc_score(y_true=y_true, y_score=y_score)
            pauc = roc_auc_score(y_true=y_true, y_score=y_score, max_fpr=max_fpr)
            per_domain = test_machine_domain in self.type_labels_hmean_1

            # ROC curve with the pAUC region shaded
            ax.plot(fpr, tpr, label=f"{'AUC_12' if per_domain else 'AUC'} {auc:.4f}")
            ax.fill_between(
                fpr,
                tpr,
                where=fpr <= max_fpr,
                color="orange",
                alpha=0.3,
                label=f"{'PAUC_1' if per_domain else 'PAUC_2'} {pauc:.4f}",
            )
            accuracy = accuracy_score(y_true=y_true, y_pred=y_pred)
            ax.set_title(f"{test_machine_domain}\nacc {accuracy:.4f}")
            ax.set_xlabel("FPR")
            ax.set_ylabel("TPR")
            ax.legend(loc="lower right")

            if per_domain:
                auc_test.append(auc)
                pauc_test_1.append(pauc)
            else:
                pauc_test_2.append(pauc)

        hmean_total_1 = hmean(auc_test + pauc_test_1)
        hmean_total_2 = hmean(auc_test + pauc_test_2)
        fig.suptitle(f"Hmean_1 {hmean_total_1:.4f} Hmean_2 {hmean_total_2:.4f}")

        return fig, hmean_total_1

    def save_pretrained_model_loss(self, model_pretrained, loss_pretrained, optimizer, knn_pretrained, hyperparameters):
        """Save the trained model, loss, optimizer, k-NN models and hyperparameters.

        Args:
            model_pretrained (nn.Module): Trained model, optionally wrapped in DataParallel.
            loss_pretrained (nn.Module): Trained loss.
            optimizer (torch.optim.Optimizer): Optimizer.
            knn_pretrained (list[NearestNeighbors] | None): k-NN model per class.
            hyperparameters (dict): Hyperparameters including ``model_name``.

        Returns:
            str: Path of the checkpoint.
        """
        if isinstance(model_pretrained, nn.DataParallel):
            model_pretrained = model_pretrained.module

        path_pretrained_model_loss = os.path.join(self.path_pretrained_models_directory, hyperparameters["model_name"])
        torch.save(
            {
                "model_state_dict": model_pretrained.state_dict(),
                "loss_state_dict": loss_pretrained.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "knn_pretrained": knn_pretrained,
                "hyperparameters": hyperparameters,
            },
            path_pretrained_model_loss,
        )
        print(f"pretrained model, loss, optimizer and hyperparameters saved to {path_pretrained_model_loss}")
        return path_pretrained_model_loss
