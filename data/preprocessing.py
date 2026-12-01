"""Preprocessing of the DCASE2024 Task 2 data.

Reads the raw ``.wav`` clips, crops them to a common length, encodes the
machine attributes as class labels and balances the training data with
augmentation and SMOTE. Every result is cached inside the dataset folder.
"""

import os
import random

import numpy as np
import pandas as pd
from audiomentations import AddGaussianNoise, Compose, PitchShift, Shift, TimeStretch
from imblearn.over_sampling import SMOTE
from scipy.io import wavfile

from data.download_data import DATA_ROOT, download_develop_data


class DataPreprocessing:
    """Load, label and balance the DCASE2024 Task 2 data.

    Each clip gets the label ``[id, attribute, condition]``: ``id`` is a unique
    clip index, ``attribute`` encodes ``<machine>_<domain>_<attributes>`` as an
    integer and ``condition`` is 0 for normal and 1 for anomaly. Train labels
    come first, so train attributes are ``0 .. num_classes_attribute() - 1``
    and attributes that only occur in the test data get higher numbers.

    Args:
        data_name (str): Name of the dataset folder, e.g. ``"develop"``.
        seed (int): Seed for ``numpy`` and ``random``.
        data_root (str, optional): Directory that holds the dataset folder.
            Defaults to the ``data`` package directory.
    """

    fs = 16000  # sampling rate in Hz
    clip_seconds = 10  # 12 s clips (ToyCar, ToyTrain) are randomly cropped to 10 s
    type_data = ["train", "test"]
    domain_data = ["source", "target"]
    label_condition_number = {"normal": 0, "anomaly": 1}

    def __init__(self, data_name, seed=2024, data_root=None):
        np.random.seed(seed)
        random.seed(seed)
        self.seed = seed
        self.data_name = data_name
        self.len_ts = self.fs * self.clip_seconds

        # dataset folder, downloaded on first use
        data_root = data_root or DATA_ROOT
        if data_name == "develop":
            download_develop_data(data_root=data_root, data_name=data_name)
        self.path_data_name_directory = os.path.join(data_root, data_name)

        # one sub folder with train/ and test/ per machine
        self.machines = sorted(
            (
                m
                for m in os.listdir(self.path_data_name_directory)
                if os.path.isdir(os.path.join(self.path_data_name_directory, m, "train"))
            ),
            key=str.lower,
        )
        self.path_machines = [os.path.join(self.path_data_name_directory, m) for m in self.machines]

        # cached metadata tables
        self.path_label_unique = self._path("label_unique.csv")
        self.path_data_timeseries_information = self._path("data_timeseries_information.csv")
        self.path_id_timeseries_analysis = self._path("id_timeseries_analysis.csv")

        # cached arrays
        self.path_train_data = self._path("train_data.npy")
        self.path_train_label = self._path("train_label.npy")
        self.path_test_data = self._path("test_data.npy")
        self.path_test_label = self._path("test_label.npy")
        self.path_train_data_smote = self._path("train_data_smote.npy")
        self.path_train_label_smote = self._path("train_label_smote.npy")

        # test groups for the hmean score: per machine and domain (hmean 1), per machine (hmean 2)
        self.type_labels_hmean_1 = [f"test_{m}_{d}" for d in self.domain_data for m in self.machines]
        self.type_labels_hmean_2 = [f"test_{m}" for m in self.machines]
        self.type_labels_hmean = self.type_labels_hmean_1 + self.type_labels_hmean_2

        # in-memory caches
        self._timeseries_information = None
        self._id_timeseries_analysis = None
        self._num_classes_attribute = None

    def _path(self, suffix):
        """Return ``<dataset folder>/<data_name>_<suffix>``."""
        return os.path.join(self.path_data_name_directory, f"{self.data_name}_{suffix}")

    def read_raw_data(self):
        """Read every ``.wav`` clip and cache data, labels and metadata.

        Clips longer than ``len_ts`` are cropped at a random start. Train and
        test data are saved as ``(n_clips, len_ts)`` arrays, labels as
        ``(n_clips, 3)`` arrays, together with the ``label_unique`` and
        ``data_timeseries_information`` tables.
        """
        data = {t: [] for t in self.type_data}
        labels = {t: [] for t in self.type_data}
        label_unique = []  # attribute names, list index = attribute number
        timeseries_information = []  # [id, name, attribute, condition, length]
        id_ts = 0

        for t in self.type_data:
            for machine, path_machine in zip(self.machines, self.path_machines):
                path_type = os.path.join(path_machine, t)
                for name_ts in sorted(f for f in os.listdir(path_type) if f.endswith(".wav")):
                    # name: section_00_<domain>_<type>_<condition>_<index>_<attributes>.wav
                    parts = os.path.splitext(name_ts)[0].split("_")
                    domain, condition, attribute = parts[2], parts[4], "_".join(parts[6:])
                    _, ts = wavfile.read(os.path.join(path_type, name_ts))

                    label_attribute = f"{machine}_{domain}_{attribute}"
                    if label_attribute not in label_unique:
                        label_unique.append(label_attribute)
                    attribute_number = label_unique.index(label_attribute)
                    condition_number = self.label_condition_number[condition]
                    timeseries_information.append(
                        [id_ts, f"{machine}/{name_ts}", attribute_number, condition_number, len(ts)]
                    )

                    # random crop to len_ts
                    if len(ts) > self.len_ts:
                        start = np.random.randint(0, len(ts) - self.len_ts + 1)
                        ts = ts[start : start + self.len_ts]

                    data[t].append(ts)
                    labels[t].append([id_ts, attribute_number, condition_number])
                    id_ts += 1

        np.save(self.path_train_data, np.array(data["train"]))
        np.save(self.path_train_label, np.array(labels["train"]))
        np.save(self.path_test_data, np.array(data["test"]))
        np.save(self.path_test_label, np.array(labels["test"]))

        pd.DataFrame(list(enumerate(label_unique)), columns=["Number", "Attribute"]).to_csv(
            self.path_label_unique, index=False
        )
        pd.DataFrame(
            timeseries_information, columns=["Id", "Name", "Attribute", "Condition", "Length"]
        ).to_csv(self.path_data_timeseries_information, index=False)
        self._timeseries_information = None
        self._num_classes_attribute = None

    def label_unique(self):
        """Return the attribute names.

        Returns:
            pandas.DataFrame: Columns ``Number`` (attribute label) and ``Attribute`` (name).
        """
        if not os.path.exists(self.path_label_unique):
            self.read_raw_data()
        return pd.read_csv(self.path_label_unique)

    def timeseries_information(self):
        """Return the metadata of every clip.

        Returns:
            pandas.DataFrame: Columns ``Id``, ``Name`` (``<machine>/<file>``),
            ``Attribute``, ``Condition`` and ``Length`` (samples before cropping).
        """
        if self._timeseries_information is None:
            if not os.path.exists(self.path_data_timeseries_information):
                self.read_raw_data()
            self._timeseries_information = pd.read_csv(self.path_data_timeseries_information)
        return self._timeseries_information

    def id_timeseries_analysis(self, keys=None):
        """Return the clip ids of each data group.

        Groups are named ``<type>``, ``<type>_<machine>``,
        ``<type>_<machine>_<domain>`` and ``<type>_<domain>_<condition>``, e.g.
        ``"test_fan_source"``. Empty groups are left out. The table is cached as
        a CSV file whose shorter columns are padded with NaN.

        Args:
            keys (str, optional): Name of the group to return.

        Returns:
            pandas.DataFrame | list[int]: The whole table, or the ids of group ``keys``.
        """
        if self._id_timeseries_analysis is None:
            if not os.path.exists(self.path_id_timeseries_analysis):
                self._build_id_timeseries_analysis()
            self._id_timeseries_analysis = pd.read_csv(self.path_id_timeseries_analysis)

        if keys is None:
            return self._id_timeseries_analysis
        return self._id_timeseries_analysis[keys].dropna().astype(int).tolist()

    def _build_id_timeseries_analysis(self):
        """Group the clip ids and save the table for :meth:`id_timeseries_analysis`."""
        info = self.timeseries_information()
        name = info["Name"].str.split("/", n=1, expand=True)
        machine, parts = name[0], name[1].str.split("_")
        domain, type_ = parts.str[2], parts.str[3]
        condition = info["Condition"]

        def ids(mask):
            return info.loc[mask, "Id"].tolist()

        groups = {}
        for t in self.type_data:
            is_type = type_ == t
            groups[t] = ids(is_type)
            for d in self.domain_data:
                for c, c_number in self.label_condition_number.items():
                    groups[f"{t}_{d}_{c}"] = ids(is_type & (domain == d) & (condition == c_number))
            for m in self.machines:
                is_machine = is_type & (machine == m)
                groups[f"{t}_{m}"] = ids(is_machine)
                for d in self.domain_data:
                    groups[f"{t}_{m}_{d}"] = ids(is_machine & (domain == d))

        table = pd.DataFrame({k: pd.Series(v, dtype=float) for k, v in groups.items() if v})
        table.to_csv(self.path_id_timeseries_analysis, index=False)

    def load_data_raw(self):
        """Return the cropped clips and their labels, reading the ``.wav`` files on first use.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ``train_data``
            ``(n_train, len_ts)`` float32, ``train_label`` ``(n_train, 3)``,
            ``test_data`` ``(n_test, len_ts)`` float32 and ``test_label`` ``(n_test, 3)``.
        """
        paths = [self.path_train_data, self.path_train_label, self.path_test_data, self.path_test_label]
        if not all(os.path.exists(p) for p in paths):
            self.read_raw_data()

        train_data, train_label, test_data, test_label = (np.load(p) for p in paths)
        return train_data.astype(np.float32), train_label, test_data.astype(np.float32), test_label

    def num_classes_attribute(self):
        """Return the number of attribute classes in the training data."""
        if self._num_classes_attribute is None:
            if not os.path.exists(self.path_train_label):
                self.read_raw_data()
            train_label = np.load(self.path_train_label)
            self._num_classes_attribute = len(np.unique(train_label[:, 1]))
        return self._num_classes_attribute

    def augmentation(self, train_data_aug, train_label_aug, k_smote=5):
        """Augment rare classes until each has ``k_smote + 1`` clips.

        Random clips of a class are augmented (noise, time stretch, pitch shift,
        shift) and appended until the class is large enough for SMOTE.

        Args:
            train_data_aug (np.ndarray): Clips of the rare classes, shape ``(n, len_ts)``.
            train_label_aug (np.ndarray): Their attribute labels, shape ``(n,)``.
            k_smote (int): Number of SMOTE neighbours.

        Returns:
            tuple[np.ndarray, np.ndarray]: Original and augmented clips and labels.
        """
        augment = Compose([AddGaussianNoise(), TimeStretch(), PitchShift(), Shift()])
        data_new, label_new = [], []

        labels, counts = np.unique(train_label_aug, return_counts=True)
        for label, count in zip(labels, counts):
            indices = np.where(train_label_aug == label)[0]
            for _ in range(k_smote + 1 - count):
                index = np.random.choice(indices)
                data_new.append(augment(train_data_aug[index], sample_rate=self.fs))
                label_new.append(label)

        if not data_new:
            return train_data_aug, train_label_aug
        return np.vstack([train_data_aug, data_new]), np.concatenate([train_label_aug, label_new])

    def smote(self, k_smote=5):
        """Return the class-balanced training data, cached as ``.npy`` files.

        Classes with at most ``k_smote`` clips are first augmented to
        ``k_smote + 1`` clips, then SMOTE oversamples every class to the size
        of the largest one.

        Args:
            k_smote (int): Number of SMOTE neighbours.

        Returns:
            tuple[np.ndarray, np.ndarray]: Data ``(n, len_ts)`` and attribute labels ``(n,)``.
        """
        if os.path.exists(self.path_train_data_smote) and os.path.exists(self.path_train_label_smote):
            return np.load(self.path_train_data_smote), np.load(self.path_train_label_smote)

        train_data, train_label, _, _ = self.load_data_raw()
        label = train_label[:, 1]
        labels, counts = np.unique(label, return_counts=True)
        is_rare = np.isin(label, labels[counts <= k_smote])

        # SMOTE needs k_smote + 1 clips per class
        data_aug, label_aug = self.augmentation(train_data[is_rare], label[is_rare], k_smote=k_smote)
        data = np.concatenate([train_data[~is_rare], data_aug])
        label = np.concatenate([label[~is_rare], label_aug])

        smote = SMOTE(random_state=self.seed, k_neighbors=k_smote)
        train_data_smote, train_label_smote = smote.fit_resample(data, label)

        np.save(self.path_train_data_smote, train_data_smote)
        np.save(self.path_train_label_smote, train_label_smote)
        return train_data_smote, train_label_smote
