import sklearn.preprocessing
import torch
import numpy as np

import pickle as pkl


from lxg.attribution import lime_limetab
from lxg.models import CoBoT, SimpleNet, CoBoTExitCode
from lxg.util import _get_targets
import interfaces

from tqdm import tqdm

##############################

# Paths
base_dir = './'
cobot_pth = base_dir + 'cobot_object.pkl'
bb_pth = base_dir + '/blackbox/model.pkl'
lime_data_pth = base_dir + '/data/lime_data.csv'
scaler_pth = base_dir + '/data/scaler.pkl'

##############################

def load_pkl(pth):
    with open(pth, 'rb') as f:
        return pkl.load(f)

def load_csv(pth):
    with open(pth, 'rb') as f:
        return np.genfromtxt(f, delimiter=',')

def load_cobot(pth):
    loaded_cobot: CoBoT = load_pkl(cobot_pth)
    cobot = CoBoT(None, None)
    cobot.__dict__.update(loaded_cobot.__dict__)
    cobot.binarized_expl_to_itemset_fn = CoBoT._binarized_expl_itemset_id
    return cobot



##############################

if __name__ == '__main__':
    ######
    ### Example to load and interact with SToBB for blackbox
    ###     Load Blackbox
    ###     Create attribution function callable
    ###     Load CoBoT Object
    ###     Verify empirical adequacy of surrogate on stored observations
    ###     Visualize information and exemplify interfaces
    ######


    ###
    # prepare black box
    ###
    bb : SimpleNet = load_pkl(bb_pth)
    inference_fn = bb.predict_batch_softmax
    _to_torch = lambda x: torch.from_numpy(x).to(torch.float)
    _model_fn = lambda x: _get_targets(inference_fn, _to_torch(x.reshape(1, -1)), bb, 'cpu').detach().numpy().item()

    ###
    # prepare attribution function
    ###
    lime_data = load_csv(lime_data_pth)  # data used to parameterize lime's sampling
    _perturb_args = {
        'model': bb,
        'inference_fn': bb.predict_batch_softmax,
        'device':'cpu'
    }
    # target class of explanation is inferred from model prediction internally
    lime_fn = lambda x: lime_limetab(**_perturb_args, data=_to_torch(x.reshape(1, -1)), baselines=lime_data)[0]\
                         .detach().numpy()[0]


    ###
    # Load cobot Object
    ###
    cobot_object = load_cobot(cobot_pth)
    cobot_object._set_callables(model_fn=_model_fn, local_explainer=lime_fn)
    observation_base = interfaces.get_observation_base(cobot_object)

    ###
    # Verify its adequacy on recorded observations
    ###
    exit_codes = []
    for i, o in tqdm(enumerate(observation_base)):
        s = o['sample']
        a = o['attribution']
        l = o['label']
        # returns exitcode without updating cobot itself, made to check adequacy
        e  = cobot_object._explain_sample(sample=s, target=l, attribution=a, no_update=True)
        exit_codes.append(e[0])
    assert [e == CoBoTExitCode.SUCCESS for e in exit_codes]

    ###
    # Visualize CoBoT
    # Generate synthetic data
    # Run first half of data through local interface
    # Run second half of data through contrastive interface
    # Visualize again
    ###

    # plot 1) diagnostics, 2) evolution of 2d boxsystems, 3) the global interface (2d UMAP visualization)
    print(f"generate plots at {cobot_object.get_n_samples()} samples")
    interfaces.plot_everything(cobot_object)

    # Generate synthetic data and run through CoBoT using the local interface
    _synth = 'noise'
    n_synth = 50
    if _synth == 'noise':
        # generate data by adding noise to recorded data
        observations = np.array([o['sample'] for o in observation_base])
        _idxs = np.random.choice(range(observations.shape[0]), size=n_synth, replace=False)
        synthetic_data = observations[_idxs] + np.random.rand(n_synth, observations.shape[1])
    else:
        # Completely synthetic data using sample mean from training data
        scaler: sklearn.preprocessing.StandardScaler = load_pkl(scaler_pth)
        synthetic_data = scaler.inverse_transform(np.random.rand(n_synth, 7))

    # use synthetic samples as "points for inquiry" and run through local interface
    # CoBoT handles updating of surrogate internally
    print(f"running {n_synth/2:.0f} samples through local interfaces")
    answers_local = []
    pretty_answers = []
    for s in tqdm(synthetic_data[:int(np.floor(n_synth/2))]):
        _, message, box = interfaces.local(cobot_object, s)
        predicted_class = message[-1]
        answers_local.append(box)
        pretty_answers.append(f"sample {interfaces.pp_vec(s)} in class {predicted_class}:\n{interfaces.pp_box(box[0])}\n")
    print("last 10 local explanations:")
    for pa in pretty_answers[-10:]:
        print(pa)

    # Draw new plots to show changes in CoBoT/surrogate
    print(f"generate plots at {cobot_object.get_n_samples()} samples")
    interfaces.plot_everything(cobot_object)

    print(f"running {n_synth/2:.0f} samples through contrastive interfaces")
    answers_contrastive = []
    pretty_answers_contr = []
    for s in tqdm(synthetic_data[int(np.floor(n_synth/2)) :]):
        box, contr, msg = interfaces.contrastive(cobot_object, s)
        answers_contrastive.append((box, contr, msg))
        pretty_answers_contr.append(msg)
    print("last 10 contrastive explanations:")
    for pa in pretty_answers_contr[-10:]:
        print(pa)

    # Draw new plots to show changes in CoBoT/surrogate
    print(f"generate plots at {cobot_object.get_n_samples()} samples")
    interfaces.plot_everything(cobot_object)

    print("exit")
