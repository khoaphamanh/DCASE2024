"""3-D visualisation of trained embeddings with UMAP or t-SNE."""

import os

import numpy as np
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from sklearn.manifold import TSNE
from umap import UMAP

from models.train import AnomalyDetection


class VisualizeEmbedding(AnomalyDetection):
    """Embed the data with a trained checkpoint and plot it in 3-D.

    Embeddings, 3-D projections and plots are cached next to the checkpoint
    as ``<checkpoint>_pretrained_embedding[_<method>][_<type_data>.html]``.
    Takes the same arguments as :class:`AnomalyDetection`.
    """

    def load_pretrained_model(self, pretrained_file):
        """Load a checkpoint saved by :meth:`AnomalyDetection.save_pretrained_model_loss`.

        Args:
            pretrained_file (str): Checkpoint file name in ``path_pretrained_models_directory``.

        Returns:
            tuple: Model, loss, k-NN models and hyperparameters.
        """
        pretrained_path = os.path.join(self.path_pretrained_models_directory, pretrained_file)
        checkpoint = torch.load(pretrained_path, map_location=self.device, weights_only=False)
        hyperparameters = checkpoint["hyperparameters"]
        emb_size = hyperparameters["emb_size"]

        model = self.load_model(emb_size=emb_size)
        model.load_state_dict(checkpoint["model_state_dict"])

        # older checkpoints store the ArcFace scale as "scaler"
        scale = hyperparameters.get("scale", hyperparameters.get("scaler"))
        loss = self.load_loss(hyperparameters["loss_type"], emb_size, margin=hyperparameters.get("margin"), scale=scale)
        loss.load_state_dict(checkpoint["loss_state_dict"])

        return model.to(self.device), loss.to(self.device), checkpoint["knn_pretrained"], hyperparameters

    def path_pretrained_embedding(self, pretrained_file, method=None):
        """Return the cache path of the embeddings, or of their projection with ``method``."""
        name = os.path.splitext(pretrained_file)[0] + "_pretrained_embedding"
        if method is not None:
            name += f"_{method}"
        return os.path.join(self.path_pretrained_models_directory, name + ".pth")

    def get_pretrained_embedding(self, pretrained_file):
        """Return the embeddings and labels of the SMOTE, train and test data (cached).

        Args:
            pretrained_file (str): Checkpoint file name.

        Returns:
            dict[str, list[np.ndarray]]: ``{split: [embedding, y_true, y_pred]}``
            with ``split`` in ``smote``, ``train``, ``test`` and attribute labels.
        """
        path = self.path_pretrained_embedding(pretrained_file)
        if os.path.exists(path):
            return torch.load(path, weights_only=False)

        model, loss, _, hyperparameters = self.load_pretrained_model(pretrained_file)
        datasets = self.load_dataset_tensor(k_smote=hyperparameters["k_smote"])
        batch_size = 8 if self.small_gpu else hyperparameters["batch_size"]

        pretrained_embedding = {}
        for split, dataset in zip(["smote", "train", "test"], datasets):
            embedding, y_true, y_pred = self.predict(model, loss, self.data_loader(dataset, batch_size))
            if y_true.ndim == 2:  # keep the attribute column
                y_true = y_true[:, 1]
            pretrained_embedding[split] = [embedding, y_true, y_pred]

        torch.save(pretrained_embedding, path)
        return pretrained_embedding

    def dimension_reduction(self, pretrained_file, method="umap"):
        """Project the embeddings of every split to 3-D and normalise them to unit length (cached).

        Args:
            pretrained_file (str): Checkpoint file name.
            method (str): ``"umap"`` or ``"tsne"``.

        Returns:
            dict[str, np.ndarray]: ``{split: (n, 3) array}``.
        """
        path = self.path_pretrained_embedding(pretrained_file, method)
        if os.path.exists(path):
            return torch.load(path, weights_only=False)

        if method == "umap":
            reducer = UMAP(n_components=3, random_state=self.seed)
        elif method == "tsne":
            reducer = TSNE(n_components=3, random_state=self.seed)
        else:
            raise ValueError(f"method must be 'umap' or 'tsne', got {method!r}")

        embedding_dimension_reduction = {
            split: self.l2_normalization(reducer.fit_transform(embedding))
            for split, (embedding, _, _) in self.get_pretrained_embedding(pretrained_file).items()
        }
        torch.save(embedding_dimension_reduction, path)
        return embedding_dimension_reduction

    @staticmethod
    def l2_normalization(embedding, eps=1e-10):
        """Scale every row of ``embedding`` to unit L2 norm."""
        norms = np.linalg.norm(embedding, axis=1, keepdims=True)
        return embedding / np.maximum(norms, eps)

    def visualize(self, pretrained_file, method="umap", type_data="train", show=True):
        """Plot the 3-D embedding of one split, coloured by the true label.

        Hovering a point shows its true and predicted attribute label. The
        figure is saved as an HTML file next to the checkpoint.

        Args:
            pretrained_file (str): Checkpoint file name.
            method (str): ``"umap"`` or ``"tsne"``.
            type_data (str): ``"train"``, ``"test"`` or ``"smote"``.
            show (bool): Open the figure in the browser.

        Returns:
            plotly.graph_objects.Figure: The figure.
        """
        embedding = self.dimension_reduction(pretrained_file, method=method)[type_data]
        _, y_true, y_pred = self.get_pretrained_embedding(pretrained_file)[type_data]

        fig = make_subplots(rows=1, cols=1, subplot_titles=["Label Prediction"], specs=[[{"type": "scatter3d"}]])
        fig.add_trace(
            go.Scatter3d(
                x=embedding[:, 0],
                y=embedding[:, 1],
                z=embedding[:, 2],
                mode="markers",
                marker=dict(size=3, color=y_true, colorscale="Viridis", colorbar=dict(title="Labels")),
                name="Label Prediction",
                customdata=np.stack([y_true, y_pred], axis=-1),
                hovertemplate=(
                    "X: %{x:.2f}<br>"
                    "Y: %{y:.2f}<br>"
                    "Z: %{z:.2f}<br>"
                    "True Label: %{customdata[0]}<br>"
                    "Predicted Label: %{customdata[1]}"
                ),
            ),
            row=1,
            col=1,
        )
        fig.update_layout(title=f"Visualize Embedding {type_data} {method}")

        path_html = os.path.splitext(self.path_pretrained_embedding(pretrained_file, method))[0]
        fig.write_html(f"{path_html}_{type_data}.html")
        if show:
            fig.show()
        return fig
