import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_openml

class NumpyRandomSeed(object):
    """
    Class to be used when opening a with clause. On enter sets the random seed for numpy based sampling, restores previous state on exit
    """
    def __init__(self, seed):
        self.seed = seed
        self.prev_random_state = None

    def __enter__(self):
        self.prev_random_state = np.random.get_state()
        np.random.seed(self.seed)

    def __exit__(self, exc_type, exc_value, exc_traceback):
        np.random.set_state(self.prev_random_state)


class TorchRandomSeed(object):
    """
    Class to be used when opening a with clause. On enter sets the random seed for torch based sampling, restores previous state on exit
    """
    def __init__(self, seed):
        self.seed = seed
        self.prev_random_state = None

    def __enter__(self):
        self.prev_random_state = torch.get_rng_state()
        torch.set_rng_state(torch.manual_seed(self.seed).get_state())

    def __exit__(self, exc_type, exc_value, exc_traceback):
        torch.set_rng_state(self.prev_random_state)

def _get_openml(id, as_array=True):
    data = fetch_openml(data_id=id, data_home='./data/', as_frame=True, cache=True)
    X, y, attribute_names = data.data, data.target, data.feature_names
    if not as_array:
        return X, y, attribute_names
    else:
        X = X.to_numpy()

        if type(y.dtype) == pd.CategoricalDtype:
            categories = y.dtype.categories
            _map = {c: i for i, c in zip(np.arange(len(categories)), categories)}
            y = y.to_numpy()
            y = np.array([_map[yc] for yc in y])
        else:
            y = y.to_numpy(dtype=int)

        if min(y) > 0:  # eg spf has classes {1, 2} ..
            y -= min(y)

        return X, y, attribute_names


'''
1. code to train the black box model

2. code to train cobot

3. interfaces to quer y cobot
'''

def _train_test_val_split(X, Y, splits=(50, 20, 30), random_state=42):
    splits = np.array(splits)
    splits = splits /np.sum(splits)
    with NumpyRandomSeed(random_state):
        nr_samples = len(X)
        split_tr = int(np.ceil(splits[0] * nr_samples))
        split_te = split_tr + int(np.ceil(splits[1] * nr_samples))
        split_val = split_tr + split_te + int(np.ceil(splits[2] * nr_samples))
        idxs = np.arange(nr_samples)
        np.random.shuffle(idxs)
        # x train, x test, x val, y train, y test, y val
    return (X[idxs[:split_tr]], X[idxs[split_tr:split_te]], X[idxs[split_te:]],
            Y[idxs[:split_tr]], Y[idxs[split_tr:split_te]], Y[idxs[split_te:]])

def _return_dataset(data: np.ndarray, target: np.ndarray, random_state, splits=(50, 20, 30), return_scaler=False):
    """
    train-test-split sklearn datasets and return as DataLoader or as numpy arrays
    :param data: data in a numpy array
    :param target: labels in numpy array
    :param batch_size: size of the batches the DataLoader returns
    :param train_size: float in (0, 1], share of data used for training data
    :param as_torch: bool, if True return DataLoader, else return
    :param random_state:
    :return: Dataloder/ tuple(array, array) training set, Dataloder/ tuple(array, array) test set, int dimensionality of data, int number of classes
    """
    X_tr, X_te, X_val, Y_tr, Y_te, Y_val = _train_test_val_split(data, target, random_state=random_state, splits=splits)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)
    X_val = scaler.transform(X_val)
    n_dim = X_tr.shape[1]
    n_classes = len(np.unique(Y_tr))

    assert np.all(np.unique(Y_tr) == np.unique(Y_te))

    X_val, Y_val = X_val[:len(X_val)], Y_val[:len(X_val)]

    if return_scaler:
        return (X_tr, Y_tr), (X_te, Y_te), (X_val, Y_val), n_dim, n_classes, scaler
    else:
        return (X_tr, Y_tr), (X_te, Y_te), (X_val, Y_val), n_dim, n_classes

def get_abalone(random_state=42, batch_sizes=(32, 1050), as_torch=True, splits=(70, 15, 15), return_scaler=False):
    # 3 class variant of abalone dataset, usually contains 28 classes
    # https://www.openml.org/search?type=data&status=active&id=1557
    # secondary mirror https://github.com/datasets/openml-datasets/tree/main/data/abalone
    id = 1557
    X, y, attribute_names = _get_openml(id)
    n_unique_vals_per_dim = [len(np.unique(X[:, i])) for i in range(X.shape[1])]
    n_classes = np.unique(y)
    # filter out non-numeric 'Sex' feature (first column)
    X = X[:, 1:]
    return *_return_dataset(X, y, random_state=random_state, splits=splits, return_scaler=return_scaler), attribute_names

def train_nn(model, X_train, y_train, epochs=200, learning_rate=0.001, seed=42):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with TorchRandomSeed(seed=seed):
        model = model.to(device)
        X_train_tensor = torch.Tensor(X_train).to(device)
        y_train_tensor = torch.Tensor(y_train).to(torch.long).to(device)  # Reshape labels

        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        loss_fn = nn.CrossEntropyLoss()  # Binary cross-entropy loss for classification

        dataset = TensorDataset(X_train_tensor, y_train_tensor)
        loader = DataLoader(dataset, batch_size=128, shuffle=True)

        for epoch in range(epochs):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = loss_fn(outputs, batch_y)
                loss.backward()
                optimizer.step()
            if epochs > 2:
                if epoch % int(0.1*epochs) == 0:
                    print(f'Epoch {epoch}/{epochs}, Loss: {loss.item()}')

    print(f'Epoch {epoch}/{epochs}, Loss: {loss.item()}')
    model = model.to('cpu')
    return model

def _get_outputs(inference_fn, data, model, device, batch_size=512):

    _data = DataLoader(TensorDataset(data), shuffle=False, batch_size=batch_size)

    try:
        _y_out = []
        for x in _data:
            _y = inference_fn(x[0].to(device))
            _y_out.append(_y.cpu())
        return torch.vstack(_y_out)
    except RuntimeError as re:
        if "CUDA out of memory" in str(re):
            model.to('cpu')
            outputs = _get_outputs(inference_fn, data, model, 'cpu')
            model.to('cuda')
            return outputs
        else:
            raise re


def _get_targets(inference_fn, data, model, device):
    return torch.argmax(_get_outputs(inference_fn, data, model, device), dim=1)

def __create_dir(dir):
    dir.mkdir(exist_ok=True, parents=True)
    return