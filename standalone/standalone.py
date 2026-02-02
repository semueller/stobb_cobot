from copy import deepcopy
from pathlib import Path

import numpy as np

import torch
from torch import optim, nn
from torch.utils.data import TensorDataset, DataLoader

from lxg.attribution import lime_limetab, integrated_gradients
from lxg.util import get_abalone, TorchRandomSeed, NumpyRandomSeed, _get_targets, __create_dir
from lxg.models import CoBoT, make_ff, CoBoTExitCode

import interfaces

from tqdm import tqdm

import pickle as pkl

def train_nn(model, X_train, y_train, epochs=15, seed=669):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with TorchRandomSeed(seed=seed):
        model = model.to(device)
        X_train_tensor = torch.Tensor(X_train).to(device)
        y_train_tensor = torch.Tensor(y_train).to(torch.long).to(device)  # Reshape labels

        optimizer = optim.Adam(model.parameters(), lr=0.001)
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

    print(f'Epoch {epoch}/{epochs}, CE-Loss: {loss.item()}')
    model = model.to('cpu')
    return model


def fit_blackbox(X_train, y_train, X_test, y_test):

    model = make_ff([n_dimensions] + [32, 32, 32, 32] + [n_classes])
    model = train_nn(model, X_train, y_train)
    return model

def init_fit_cobot(blackbox, cobot_data, lime_data, local_explainer_str='ig'):

    #
    # SET UP OBSERVATIONS
    #
    # helper functions for integrated gradients
    inference_fn = blackbox.predict_batch_softmax  # callable used by attribution method
    _to_torch = lambda x: torch.from_numpy(x).to(torch.float)
    model_fn = lambda x: (_get_targets(inference_fn, _to_torch(x.reshape(1, -1)), blackbox, 'cpu')
                           .detach().numpy().item())
    print(f"precompute black box predictions")
    bb_predictions = _get_targets(inference_fn, _to_torch(cobot_data), blackbox, 'cpu').detach().numpy()
    print(f"precompute attributions")

    if local_explainer_str == 'lit':
        _perturb_args = {
            'model': blackbox,
            'inference_fn': inference_fn,
        }
        attributions = lime_limetab(**_perturb_args, data=_to_torch(cobot_data), baselines=lime_data)[0]
        expl_callable = lambda x: lime_limetab(**_perturb_args, data=_to_torch(x.reshape(1, -1)), baselines=lime_data)[0] \
                .detach().numpy()[0]
    elif local_explainer_str == 'ig':
        _grad_expls_args = {
            'model': blackbox,
            'inference_fn': inference_fn,
            'n_samples': 300,
            'subtract_baseline': True,
            'baselines': None  # data was normalized, default 0-baseline = mean baselines
        }
        attributions =  integrated_gradients(**_grad_expls_args, data=_to_torch(cobot_data))[0]
        expl_callable = lambda x: integrated_gradients(**_grad_expls_args, data=_to_torch(x.reshape(1, -1)))[0].detach().numpy()[0]


    cobot = CoBoT(
                model_fn=model_fn,
                local_explainer_fn=expl_callable,
                binarized_expl_to_itemset_fn=CoBoT._binarized_expl_itemset_id,
                k=2, n_classes=3
            )

    update_history = []
    print("build surrogate on all available samples")
    for i, (sample, label, attribution) in enumerate(zip(cobot_data, bb_predictions, attributions)):
        print(f"{i+1}/{len(cobot_data)}")
        n_updates = cobot._n_updates
        add_observation(cobot=cobot, sample=sample, label=label, attribution=attribution.detach().numpy())

    return cobot


def add_observation(cobot, sample, label=None, attribution=None):
    try:
        ec = cobot._explain_sample(sample=sample, target=label, attribution=attribution)
        # print(ec)
    except ValueError:
        subspace_error_unrecoverable = True
        print(f"subspace error unrecoverable")
    return cobot

if __name__ == '__main__':

    path_prefix = 'standalone/standalone_results'
    __create_dir(Path(path_prefix))


    with TorchRandomSeed(669):
        with NumpyRandomSeed(669):

            (X_train, y_train), (X_test, y_test), (X_val, y_val), n_dimensions, n_classes, scaler, feature_names =\
                get_abalone(random_state=11880, as_torch=False, splits=(45, 40, 15), return_scaler=True)
            # misc info for pretty print
            cobot_data = np.concatenate([X_train, X_test, X_val])  # == all available observations-samples
            print(f"n_samples = ({len(X_train)}, {len(X_test)}, {len(X_val)}")
            print(f"fitting neural net")
            blackbox = fit_blackbox(X_train, y_train, X_test, y_test)

            test_acc = np.mean(y_test == torch.argmax(blackbox(torch.from_numpy(X_test).to(torch.float)), dim=1).numpy())
            print(f"neural net test accuracy: {test_acc}")
            pkl.dump(blackbox, open(path_prefix+'/blackbox.pkl', 'wb'))

            local_explainer_str = 'lit'  # chooses what attribution method to use; 'ig' integrated gradients or  'lit'  lime
            cobot = init_fit_cobot(blackbox, cobot_data, lime_data=X_train, local_explainer_str=local_explainer_str)
            cobot.info['featurenames'] = [
               'Length',
               'Diameter',
               'Height',
               'Whole_weight',
               'Shucked_weight',
               'Viscera_weight',
                'Rings'
            ]
            cobot.info['scaler'] = scaler # sklearn StandardScaler
            cobot.info['note'] = 'according to original dataset description, features were scaled by 1/200 as pre-processing'

            __create_dir(Path(path_prefix+'/blackbox'))
            c = deepcopy(cobot)
            c._deref_callables()
            pkl.dump(c, open(path_prefix+'/cobot_object.pkl', 'wb'))

            observation_base = interfaces.get_observation_base(cobot)

            ###
            # Verify its adequacy on recorded observations
            ###
            exit_codes = []
            for i, o in tqdm(enumerate(observation_base)):
                s = o['sample']
                a = o['attribution']
                l = o['label']
                # returns exitcode without updating cobot itself, made to check adequacy
                e = cobot._explain_sample(sample=s, target=l, attribution=a, no_update=True)
                exit_codes.append(e[0])
            assert [e == CoBoTExitCode.SUCCESS for e in exit_codes]


            ### Same as show_example.py: ###

            ###
            # Visualize CoBoT
            # Generate synthetic data
            # Run first half of data through local interface
            # Run second half of data through contrastive interface
            # Visualize again
            ###

            # plot 1) diagnostics, 2) evolution of 2d boxsystems, 3) the global interface (2d UMAP visualization)
            print(f"generate plots at {cobot.get_n_samples()} samples")
            interfaces.plot_everything(cobot, pfx=path_prefix+'/plots')

            # Generate synthetic data and run through CoBoT using the local interface
            n_synth = 500
            # generate data by adding noise to recorded data
            observations = np.array([o['sample'] for o in observation_base])
            _idxs = np.random.choice(range(observations.shape[0]), size=n_synth, replace=False)
            synthetic_data = observations[_idxs] + np.random.rand(n_synth, observations.shape[1])

            # use synthetic samples as "points for inquiry" and run through local interface
            # CoBoT handles updating of surrogate internally
            print(f"running {n_synth / 2:.0f} samples through local interfaces")
            answers_local = []
            pretty_answers = []
            for s in tqdm(synthetic_data[:int(np.floor(n_synth / 2))]):
                _, message, box = interfaces.local(cobot, s)
                predicted_class = message[-1]
                answers_local.append(box)
                pretty_answers.append(
                    f"sample {interfaces.pp_vec(s)} in class {predicted_class}:\n{interfaces.pp_box(box[0])}\n")
            print("last 10 local explanations:")
            for pa in pretty_answers[-10:]:
                print(pa)

            # Draw new plots to show changes in CoBoT/surrogate
            print(f"generate plots at {cobot.get_n_samples()} samples")
            interfaces.plot_everything(cobot, pfx=path_prefix+'/plots')

            print(f"running {n_synth / 2:.0f} samples through contrastive interfaces")
            answers_contrastive = []
            pretty_answers_contr = []
            for s in tqdm(synthetic_data[int(np.floor(n_synth / 2)):]):
                box, contr, msg = interfaces.contrastive(cobot, s)
                answers_contrastive.append((box, contr, msg))
                pretty_answers_contr.append(msg)
            print("last 10 contrastive explanations:")
            for pa in pretty_answers_contr[-10:]:
                print(pa)

            # Draw new plots to show changes in CoBoT/surrogate
            print(f"generate plots at {cobot.get_n_samples()} samples")
            interfaces.plot_everything(cobot, pfx=path_prefix+'/plots')

            print("exit")
