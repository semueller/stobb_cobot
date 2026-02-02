import logging

import numpy as np

import torch
from torch.utils.data import TensorDataset, DataLoader

from lime import lime_tabular

from .util import _get_targets



def _calc_gradients(model, data, inference_fn=None, device='cpu', return_outputs=False):
    """
    calculates gradients of data wrt. labels for inference_fn on device
    :param inference_fn: callable that returns full model output for a datum
    :param data: iterable containing the data
    :param device: device to where data is loaded
    :return:
    """
    if inference_fn is None:
        inference_fn = model
    model.zero_grad()
    gradients = []
    if return_outputs:
        _outputs = []
    try:
        with torch.set_grad_enabled(True):
            for i, (x, y) in enumerate(data):
                x = x.to(device).requires_grad_()
                y = y.to(device)
                outputs = inference_fn(x)
                # _selected_outputs = outputs[:, y]  # since y is a tensor and not a scalar this doesn't work
                # see: e=torch.eye(10); y=torch.arange(10); torch.gather(e, 1, y.unsqueeze(1)).squeeze() return vector of just 1.'s
                _selected_outputs = torch.gather(outputs, 1, y.unsqueeze(1)).squeeze()
                grads = torch.autograd.grad(torch.unbind(_selected_outputs), x)
                gradients.append(grads[0].to('cpu').detach())
                if return_outputs:
                    _outputs.append(outputs.to('cpu').detach())

        if return_outputs:
            return torch.vstack(gradients), torch.vstack(_outputs)
        else:
            return torch.vstack(gradients)

    except RuntimeError as re:
        if "CUDA out of memory" in str(re):
            logging.warning(f"attribution._calc_gradients: CUDA out of memory. Retrying on CPU.")
            model.to('cpu')  # this is why we need the model
            # value of return_outputs doesn't matter for the return syntax
            return_value = _calc_gradients(model, data, inference_fn=inference_fn,
                                           device='cpu', return_outputs=return_outputs)
            logging.warning(f"attribution._calc_gradients: Loading model back to GPU.")
            model.to('cuda')  # putting model back
            return return_value
        else:
            raise re

def integrated_gradients(model, data, targets=None, inference_fn=None, baselines=None, n_samples=100, simplified=False,
                         calc_paths=None, calc_baselines=None, fit_baseline_data=False, device=None, outputmode=None,
                         pre_process_fn=None, return_convergence_delta=False, _batch_size=256,
                         subtract_baseline=False):
    """
    :param model: Classifier model
    :param data: input data, batch first
    :param targets: target class to compute attribution for, if None, inference is run on samples once and predicted class is chosen
    :param inference_fn: optional, function used to run inference with. If None then inference_fn=model
    :param baselines: if none given, zero baseline is used,
        "integral approximated with left riemannian integration plus inclusion of final point",
        ie we interpolate linearly , x_0 + t(x - x_0) t = [0., ..., 1.], and include start and end points
    :param n_samples: number of steps between baseline and input -> actual steps = steps+2; only used when calc_paths is not a callable
    :param simplified: return attribution of shape (1, seqlen), accumulate attribution for each vector
            if false, returns all collected gradients of size [n_samples, n_steps, seqlen, embedding_size]
    :param calc_paths: needs to return paths between all samples as well as distance between consecutive samples
    :param calc_baselines: must return one baseline per sample
    :return:
    """

    if device is None:
        device = next(model.parameters()).device  #  this looks ugly but is apparently the way to go in vanilla pytorch

    if inference_fn is None:
        inference_fn = model

    _use_tuple = isinstance(data, tuple)

    # data = data[:2]
    # targets = targets[:2]

    if pre_process_fn is not None:
        model = model.to('cpu')
        data = data.to('cpu')
        data = pre_process_fn(data)
        model = model.to(device)

    ## put everything on cpu for now
    if _use_tuple:
        data = data[0].to('cpu')
    else:
        data = data.to('cpu')

    input = data

    # support multiple baselines per sample?
    if callable(calc_baselines):
        baselines = calc_baselines(data)  # (samples, model)?
    if baselines is None:
        baselines = torch.zeros_like(input)
    elif fit_baseline_data:
        if len(baselines.shape) == 1:
            baselines = np.expand_dims(baselines, axis=0)
        baselines = np.repeat(baselines, len(input), 0)


    # paths.size = [n_samples, n_steps, seqlen, embedding]
    paths, scaling = None, None
    if callable(calc_paths):
        paths, scaling = calc_paths(baselines, input, n_samples)
    else:
        # fallback: straight line between baseline and input,
        p = np.linspace(baselines, input, num=n_samples, dtype=np.float32)#, retstep=True)
        paths = torch.tensor(p).swapaxes(0, 1).requires_grad_()
        scaling = 1. / n_samples

    assert scaling is not None and paths is not None

    targets_was_none = targets is None
    if targets is None:
        targets = _get_targets(inference_fn, data, model, device)


    output_shape = inference_fn(paths[0].to(device)).shape
    # places gradients in attribution
    _prev_train_state = model.training
    model.train(True)
    attribution = torch.zeros_like(paths)
    outputs = torch.zeros(*paths.shape[:2], output_shape[1])
    for i in range(paths.shape[0]):
        _path_one_sample = paths[i]
        _target_output = targets[i].expand(paths.shape[1])
        _dataset = DataLoader(TensorDataset(_path_one_sample, _target_output), shuffle=False, batch_size=_batch_size)
        attribution[i], outputs[i] = _calc_gradients(model=model, data=_dataset,
                                      inference_fn=inference_fn, device=device, return_outputs=True)
    model.train(_prev_train_state)


    if hasattr(scaling, 'shape') and scaling.shape == paths.shape[:-1]:
        for _ in range(paths.shape[0]):
            attribution[0] = attribution[0] * scaling[0].unsqueeze(-1)
    else:
        if np.isscalar(scaling):
            scaling = torch.full((n_samples,), scaling)
        if scaling.shape[:2] != (input.shape[0], n_samples):
            for _ in range(len(paths.shape[2:])):
                scaling = scaling.unsqueeze(-1)
            for i in range(attribution.shape[0]):
                attribution[i] *= scaling

    # sum up over path
    attribution = torch.sum(attribution, dim=1)

    if simplified:
        attribution = torch.sum(attribution, dim=-1)

    if _use_tuple:
        attribution = (attribution,)  # OMG DUH GRHNG

    _numerical_delta = torch.nan
    if outputmode == 'full' or return_convergence_delta:

        at_baseline = torch.gather(outputs[:, 0], -1, targets.unsqueeze(1)).squeeze()
        at_sample = torch.gather(outputs[:, -1], -1, targets.unsqueeze(1)).squeeze()
        diff = at_sample - at_baseline
        # for tabular data -> obtain attribution mass of each sample
        _global_attrs = attribution * (data - baselines)
        _sums = torch.sum(_global_attrs, -1)
        # for non-tabular data we need to keep summing
        while len(_sums.shape) > 1:
            _sums = torch.sum(_sums, -1)
        _numerical_delta = torch.abs(diff - _sums)

    if subtract_baseline:
        attribution = attribution * (data - baselines)

    if outputmode == 'full':
        if targets_was_none:
            return attribution, paths, scaling, _numerical_delta, targets
        return attribution, paths, scaling, _numerical_delta


    if return_convergence_delta:
        if targets_was_none:
            return attribution, _numerical_delta, targets
        return attribution, _numerical_delta

    if targets_was_none:
        return attribution, targets

    return attribution



def lime_limetab(model, data, targets=None, inference_fn=None, baselines=None, device=None):
    """
    torch wrapper for LimeTabularExplainer of original lime package
    Configuration for LimeTabularExplainer:
       outputs explanation for predicted class only; euclidean distance; draws 5000 synthetic samples;
       discretize continuous = False; sample around instance = True

    :param model: model
    :param data: input data, expects first dim to be batchsize
    :param targets: target class to compute attribution for, if None, inference is run on samples once and predicted class is chosen
    :param inference_fn: optional, function used to run inference with. If None then inference_fn=model
    :param baselines: defaultis None; scalar, single baseline or one baseline per input
    :param n_samples: default 25; number of samples to train regression on
    :param distance_mode: default "cosine"; distance mode to be used in loss for surrogate model, alternatively "euclidean"
    :return: Attribution scores computed by Lime
    """

    if device is not None:
        model = model.to(device)

    if device is None:
        device = next(model.parameters()).device

    if inference_fn is None:
        inference_fn = model

    targets_was_none = targets is None
    if targets is None:
        targets = _get_targets(inference_fn, data, model, device)

    n_features = data.shape[1]
    explainer = lime_tabular.LimeTabularExplainer(
        training_data=baselines, # training dataset, used to estimate parameters for perturbation method
        mode="classification",
        feature_names=[f'feature_{i}' for i in range(n_features)],
        discretize_continuous=False,
        sample_around_instance=True, # default False
        # kernel=None,
    )
    _prev_train_state = model.training
    model.train(False)
    attributions = []

    def torch_numpy_predict_fn(inference_fn):
        def predict_fn(data):
            data_torch = torch.from_numpy(data).float()  # Convert to PyTorch tensor
            if len(data_torch.shape) < 2:
                data_torch = data_torch.unsqueeze(0)
            output = inference_fn(data_torch)  # Get model predictions
            return output.detach().numpy()  # Convert to NumPy for LIME

        return predict_fn
    lime_forward = torch_numpy_predict_fn(inference_fn)

    def li_attr_array(li_attr):
        # print(li_attr.local_exp)
        assert len(li_attr.local_exp) == 1
        a = next(iter(li_attr.local_exp.values()))  # is a dict? 1 is key
        a = np.array([a[0][1], a[1][1]])
        return a
    targets = np.array(targets)
    for d, t in zip(data, targets):
        d = np.array(d)
        explanation = explainer.explain_instance(data_row=d,
                                                 predict_fn=lime_forward,
                                                 labels=(t,),
                                                 top_labels=1,
                                                 num_samples=5000,
                                                 num_features=n_features,
                                                distance_metric='euclidean',
                                                # sampling_method='gaussian', # 'gaussian' or 'lhs'
                                                )
        attribution = explanation.local_exp[t]
        attribution = [a[1] for a in sorted(attribution, key=lambda x: x[0], reverse=True)]
        attributions.append(attribution)
    attributions = torch.tensor(attributions)
    model.train(_prev_train_state)

    if targets_was_none:
        return attributions, targets
    return attributions
