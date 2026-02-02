from copy import deepcopy

from pathlib import Path

import numpy as np


import matplotlib as mpl
from matplotlib import patches
from umap import UMAP

from lxg.models import CoBoT, CoBoTExitCode
from lxg import util

from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap

##############################
def __create_dir(dir):
    dir.mkdir(exist_ok=True, parents=True)
    return

featurenames =  [
               'Length',
               'Diameter',
               'Height',
               'Whole_weight',
               'Shucked_weight',
               'Viscera_weight',
                'Rings'
            ]

# scaling of training data
mean_ = np.array([0.520795212765958, 0.4056117021276591, 0.13939893617021262, 0.820316223404256, 0.35531755319148906,
         0.178780585106383, 0.23650505319148912])
scale_ = np.array([0.12030277882951707, 0.09973181203179525, 0.04595338061946725, 0.49282831116391135, 0.22167737893204933,
          0.11059324731549076, 0.13985944350393792])


##############################

def rect_contains(rect, sample):
    lower = [l<=s for l, s in zip(rect.lower_bounds, sample)]
    upper = [s<=l for l, s in zip(rect.upper_bounds, sample)]
    return all(lower) and all(upper)

def get_support_labels(cbx, itemset, support_idxs_itemset):
    samples = []
    labels = []
    boxes = cbx.boxsystems[itemset]
    boxes = [b[0] for b in boxes]
    assert len(cbx.samples) == len(cbx.labels)
    supp_samples = [cbx.samples[i] for i in support_idxs_itemset]
    supp_labels = [cbx.labels[i] for i in support_idxs_itemset]
    for s, l in zip(supp_samples, supp_labels):
        _s = [s[i] for i in itemset]
        if np.any([rect_contains(box, _s) for box in boxes]):
            samples.append(s)
            labels.append(l)
    return samples, labels

##############################

def get_observation_base(cobot):
    samples = cobot.samples
    attrs = cobot.explanations
    labels = cobot.labels.tolist()
    return [{'sample':s, 'attribution': a, 'label':l} for s, a, l in zip(samples, attrs, labels)]

def pp_vec(x, precision=2):
    x = (np.array(x)*scale_ + mean_) * 200
    return np.array2string(
        x,
        formatter={'float_kind': lambda v: f"{v:.{precision}f}"}
    )

def pp_box(box):
    # pretty print a box
    # original dataset description states that features were pre-processed by scaling with 1/200;
    # this is accounted for in addition to standard normalization
    dims = []
    _left, _right = np.zeros((7,)), np.zeros((7,))
    for constraint in box:
        dim, (left, right) = constraint
        dims.append(dim)
        _left[dim] = left
        _right[dim] = right

    left = ((_left*scale_) +mean_) * 200
    right = ((_right*scale_) + mean_) * 200

    _box_str = "["
    for d in dims:
        f = featurenames[d]
        s = f"{f} in [{left[d]:.2f}, {right[d]:.2f}] and "
        _box_str += s
    _box_str = _box_str[:-5] + "]" # remove last " and "
    return _box_str


################


def plot_itemset_boxsystem(itemset, boxsystem, samples, labels, x_lim, y_lim, path=None):
    colors = [f"C{label}" for label in labels]
    _eps = 0.05
    if samples.shape[1] != len(itemset):
        samples = samples[:, itemset]
    print(f"itemset = {itemset}")
    fig, axs = plt.subplots(1, 1, figsize=(20, 10), constrained_layout=True)
    def plot_rect_2d(fig, _ax, rect, **kwargs):
        min_size = 1e-2
        try:
            (xmin, xmax), (ymin, ymax) = rect
        except ValueError:
            print(f"value error from rectangle {rect}")
            (xmax, ymax) = rect[0]
            xmin, ymin = xmax+1e-10, ymax+1e-10

        width = xmax - xmin
        height = ymax - ymin
        if width > 1e-10 and height > 1e-10:
            _ax.add_patch(patches.Rectangle(
                (xmin, ymin), width, height,
                **kwargs
            ))
        elif width <= 1e-10 and height <= 1e-10:
            _ax.scatter(xmax-0.5*(xmax-xmin), ymax-0.5*(ymax-ymin), marker='s', **kwargs)
        elif width <= 1e-10:
            _ax.plot([xmin, xmin], [ymin, ymax], linewidth=1, c=kwargs['facecolor'], alpha=kwargs['alpha'])
        elif height <= 1e-10:
            _ax.plot([xmin, xmax], [ymin, ymin], linewidth=1, c=kwargs['facecolor'], alpha=kwargs['alpha'])
        else:
            raise ValueError

    ax = axs

    x_lim = (x_lim[0] - _eps, x_lim[1] + _eps)
    y_lim = (y_lim[0] - _eps, y_lim[1] + _eps)
    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)
    for block, theta, label in boxsystem:
        plot_rect_2d(fig, ax, block, edgecolor='none', facecolor=f"C{label}", alpha=0.2)
    ax.scatter(samples[:, 0], samples[:, 1], marker='.', c=colors, alpha=0.5)
    # fig.suptitle(f"{itemset}")
    if path is not None:
        plt.savefig(path, bbox_inches='tight')
        path = str(path)[:-4]+'.pgf'
        plt.savefig(path, bbox_inches='tight', format='pgf')
        plt.close()
    ## plt.show()
    plt.close()

################

def local(cobot, sample):
    exitcode, message, box = cobot._explain_sample(sample)
    assert exitcode == CoBoTExitCode.SUCCESS
    return exitcode, message, box

def dist_boxes_center_eucl(a, b):
    # euclidean distance of box centers
    _center_a = np.array([(_a[1][0] + _a[1][1])/2. for _a in a])
    _center_b = np.array([(_b[1][0] + _b[1][1])/2. for _b in b])
    return np.linalg.norm(_center_a - _center_b)

def contrastive(cobot, sample, dist_fn=dist_boxes_center_eucl):
    box, boxsystem, label = cobot._get_containing_box_and_boxsystem(sample)
    _l, _closest_box = None, None
    _closest_dist = np.inf
    for l in range(len(boxsystem)):
        if l == label:
            continue # don't compare
        class_boxes = boxsystem[l]
        for b in class_boxes:
            d = dist_fn(box, b)
            if d < _closest_dist:
                _closest_dist = d
                _closest_box = b
                _l = l
    msg = f"sample {pp_vec(sample)} predicted class {label},\n\t contained in box {pp_box(box)}\n"
    if _l is None:
        msg += "\t no other classes in subspace"
    else:
        msg += f"\t closest other class is class {_l} with box {pp_box(_closest_box)}"
    return dict(label=label, box=box), dict(label=_l, box=_closest_box), msg


def global_umap2d_visualiztion(cbx: CoBoT, pfx=None, task=None, k=None, ex='lit', seed=-1):
    task = 'abalone'
    k = cbx.max_subspace_size
    samples = cbx.samples
    labels = cbx.labels
    n_itemsets_orig = len(cbx.support_idxs)
    if n_itemsets_orig != 16:
        return
    # circle, tri up, square, star, thin X
    _markers = ['o','^', 's', 'x', '*', 'd', '+']
    print(f"n_itemsets = {len(cbx.support_idxs)}")
    if len(cbx.support_idxs) > 19: #
        cbx = deepcopy(cbx)
        _keep = sorted([(k, len(v)) for k, v in cbx.support_idxs.items()],
                       key = lambda x: -x[1])[:19]
        cbx.support_idxs = {i[0]: cbx.support_idxs[i[0]] for i in _keep}
        cbx.itemsets = [k[0] for k in _keep]

    # colors
    itemset_to_sample_idx = cbx.support_idxs
    itemsets = cbx.itemsets
    itemsets_idx = {i: j for j, i in enumerate(itemsets)}
    n_colors = len(itemsets)
    # cmap = sns.color_palette("husl", n_colors)
    if len(itemsets) <= 10:
        name = 'tab10'
        cmap = plt.get_cmap(name, n_colors)
    elif len(itemsets) <= 19:
        name = 'tab20'
        base_cmap = plt.get_cmap(name, n_colors)
        colors = base_cmap(np.arange(n_colors))  # shape (n,4) RGBA array

        # build new ordering: all evens first, then all odds
        evens = np.arange(0, n_colors, 2)
        odds = np.arange(1, n_colors, 2)
        new_order = np.concatenate([evens, odds])

        shuffled_colors = colors[new_order]

        # wrap back into a colormap
        cmap = ListedColormap(shuffled_colors, name=f"{name}_shuffled")
    else:
        name = 'gist_rainbow'
        cmap = plt.get_cmap(name, n_colors)
    print("start dimensionality reduction...")

    U = UMAP(n_components=2, n_neighbors=5, random_state=42)#, metric='sqeuclidean')
    _samples_2d = U.fit_transform(samples)

    print("... obtained 2d embedding")
    # compute umap for all samples but now filter samples to only inlcude the ones appearing in the support sets
    with mpl.rc_context({
        "axes.labelsize": 14,
        "legend.fontsize": 16,
    }):
        colors = cmap(np.arange(n_colors))
        fig, ax = plt.subplots(figsize=(20, 18))
        alpha = 1.
        marker_size = 10
        for itemset in itemsets:
            idxs = itemset_to_sample_idx[itemset]
            for i in idxs:
                s = _samples_2d[i]
                l = labels[i]
                c = colors[itemsets_idx[itemset]]
                m = _markers[l]
                if m in ['o', '^', 's', 'D']:
                    ax.scatter(s[0], s[1], edgecolors=c, facecolors='none',
                               marker=m, alpha=alpha, s=marker_size)
                else:
                    ax.scatter(s[0], s[1], c=c, marker=m,
                               alpha=alpha, s=marker_size)

        legend_handles = []
        if n_colors < 20:
            for itemset in itemsets:
                _lh = ax.scatter([], [], c=colors[itemsets_idx[itemset]], label=f'{itemset}')
                legend_handles.append(_lh)
        for l in np.unique(labels):
            if _markers[l] == 'x':
                _lh = ax.scatter([], [], color='k',
                                 label=f'C{l}', marker=_markers[l])

            else:
                _lh = ax.scatter([], [], facecolors='none', edgecolors='k',
                                 label=f'C{l}', marker=_markers[l])
            legend_handles.append(_lh)

        # after fig.subplots_adjust(top=..., bottom=..., etc.)
        legend1 = ax.legend(
            handles=legend_handles,
            fontsize=14,
            loc='lower left',
            frameon=False,
            bbox_to_anchor=(0., 1.02, 1., 0.15),  # (x0, y0, width, height) in axes coords
            mode='expand',
            ncol=int(np.ceil((n_colors + cbx.n_classes) / 2)),
            borderaxespad=0
        )
        ax.add_artist(legend1)

        if pfx is None:
            pth = f'./plots/umap2d_{len(cbx.samples)}'
        else:
            pth = f'{pfx}/umap2d_{len(cbx.samples)}'
        util.__create_dir(Path(pth))
        name = f'{task}_k={k}_ex={ex}'
        if legend1 is not None:
            plt.savefig(f'{pth}/{name}.pgf', format='pgf',
                        bbox_inches='tight',
                        bbox_extra_artists=[legend1])
            plt.savefig(f'{pth}/{name}.pdf', format='pdf',
                        bbox_inches='tight',
                        bbox_extra_artists=[legend1])
        else:
            plt.savefig(f'{pth}/{name}.pgf', format='pgf',
                        bbox_inches='tight')
            plt.savefig(f'{pth}/{name}.pdf', format='pdf',
                        bbox_inches='tight')
        fig.suptitle(f'{task} | ex={ex} |  k={k} | n_itemsets = {n_itemsets_orig} | id={seed}')
        plt.savefig(f'{pth}/{name}.png')#, bbox_inches='tight')
        # plt.show()
        plt.close()

def plot_history_2d_boxsystems(cobot, pfx):

    final_cbx = cobot

    x_lims, y_lims = {}, {}
    for itemset, boxsystem in final_cbx.boxsystems.items():
        if len(itemset) != 2:
            continue
        _x_lim, _y_lim = (np.inf, -np.inf), (np.inf, -np.inf)
        for b in boxsystem:
            (rect, _, _) = b
            lx, ly = rect.lower_bounds
            ux, uy = rect.upper_bounds
            _x_lim = (min(lx, _x_lim[0]), max(ux, _x_lim[1]))
            _y_lim = (min(ly, _y_lim[0]), max(uy, _y_lim[1]))

        x_lims[itemset] = _x_lim
        y_lims[itemset] = _y_lim

    _boxsystems_history = {k: [] for k in final_cbx.boxsystems.keys()}
    _boxsystems_history_supports = {k: [] for k in final_cbx.boxsystems.keys()}
    for cbx in cobot._history_cobot:
        for itemset, boxsystem in cbx.boxsystems.items():
            if len(itemset) != 2:
                continue
            if len(_boxsystems_history[itemset]) > 0:
                if _boxsystems_history[itemset][-1] == boxsystem:
                    continue

            _support = cbx.support_idxs[itemset]
            _samples_orig = np.array(cbx.samples)[_support]
            _labels_orig = np.array(cbx.labels)[_support]
            _samples, _labels = get_support_labels(cbx, itemset, _support)
            _samples = np.array(_samples)
            _boxsystems_history_supports[itemset].append((_samples, _labels))
            _boxsystems_history[itemset].append(boxsystem)
    for itemset in _boxsystems_history.keys():
        if len(itemset) != 2:
            continue
        if pfx is None:
            pth = f'./plots/itemsets/{itemset}/'
        else:
            pth = f'{pfx}/itemsets/{itemset}/'
        __create_dir(Path(pth))
        boxs = _boxsystems_history[itemset]
        data = _boxsystems_history_supports[itemset]
        x_lim = x_lims[itemset]
        y_lim = y_lims[itemset]
        for i, (bx, (d, l)) in enumerate(zip(boxs, data)):
            plot_itemset_boxsystem(itemset, bx, d, l, x_lim, y_lim,
                                   path=Path(pth, f'{i}.png'))

def plot_diagnostics_history(cobot: CoBoT, pfx=None):
    history = cobot.history
    n_steps = len(cobot.samples)
    __create_dir(Path('./plots'))
    if pfx is None:
        fname = f'./plots/abalone-top_k={cobot.max_subspace_size}-lit-{n_steps}.png'
    else:
        fname = f'{pfx}/abalone-top_k={cobot.max_subspace_size}-lit-{n_steps}.png'

    DISPLAY_CODES = [
        CoBoTExitCode.SUCCESS,
        CoBoTExitCode.ITEMSET_MISSING,
        CoBoTExitCode.NO_BOXES,
        CoBoTExitCode.WRONG_LABEL,
        CoBoTExitCode.ATTRIBUTION_ERROR
    ]

    EXIT_CODE_COLORS = {
        CoBoTExitCode.ITEMSET_MISSING: "#999999",  # medium gray
        CoBoTExitCode.SUCCESS: "#4daf4a",  # soft green
        CoBoTExitCode.WRONG_LABEL: "#e41a1c",  # rich red
        CoBoTExitCode.NO_BOXES: "#377eb8",  # medium blue
        CoBoTExitCode.ATTRIBUTION_ERROR: "#984ea3"  # purple,
    }

    filtered_history = [(t, code) for t, code in history if code in DISPLAY_CODES]
    if not filtered_history:
        print("None of the relevant exit codes were found. Congratulations, I guess?")
        return

    n_success, n_not_success = 0, 0
    success_ratios = []
    for u in cobot.history:
        if u[1] == CoBoTExitCode.SUCCESS:
            n_success += 1
        else:
            n_not_success += 1
        success_ratios.append(n_success / (n_success + n_not_success))

    # 1) new figure size, no constrained layout
    fig, axs = plt.subplots(figsize=(15, 7), constrained_layout=False)

    # 2) shove the axes down to make room for legends above
    fig.subplots_adjust(top=0.7, bottom=0.2, left=0.1, right=0.9)

    # data
    _update_ticks = [i[0] for i in cobot.history
                     if i[1] not in [CoBoTExitCode.SUCCESS, CoBoTExitCode.ATTRIBUTION_ERROR]]
    comp = cobot.history_compression
    if _update_ticks[-1] < n_steps:
        _update_ticks.append(n_steps)
    if len(_update_ticks) > len(comp):
        _comp_last_tick = 1- (cobot._n_boxes/n_steps)#@ comp[-1] + (n_steps - _update_ticks[-1]) / n_steps  #
        comp.append(_comp_last_tick)


    succ_x, succ_y = list(np.arange(len(success_ratios))), success_ratios
    if succ_x[-1] < n_steps - 1:
        succ_x.append(n_steps - 1)
        succ_y.append(succ_y[-1])

    # main axis plots
    l1, = axs.plot(_update_ticks, comp, c='tab:red', label='Compression')
    # l2, = axs.plot(_update_ticks, valp, c='tab:green', label='Validation Accuracy')
    l3, = axs.plot(succ_x, succ_y, c='tab:purple', label='Success Rate')
    # lcoverage, = axs.plot(_update_ticks, coverage, c='tab:cyan', label='Coverage')
    axs.set_ylim(0, 1)
    axs.set_xlim(-5, len(cobot.history))

    # axs.scatter(_update_ticks, [0.0]*len(_update_ticks), c='k', marker='|', s=3)

    # twin axis plots
    ax2 = axs.twinx()

    axs.set_xlabel('Number of observations')
    axs.set_ylabel('Ratios')
    ax2.set_ylabel('Counts')

    _h_n_singletons = cobot.history_n_singletons
    if len(_update_ticks) > len(_h_n_singletons):
        _h_n_singletons.append(_h_n_singletons[-1])
    _h_n_boxes = cobot.history_n_boxes
    if len(_update_ticks) > len(_h_n_boxes):
        _h_n_boxes.append(_h_n_boxes[-1])

    l4, = ax2.plot(_update_ticks, _h_n_singletons, c='tab:blue', label='\#Singletons')
    l5, = ax2.plot(_update_ticks, _h_n_boxes, c='tab:orange', label='\#Boxes')

    axs.tick_params(axis='both', labelsize=11)
    ax2.tick_params(axis='y', labelsize=11)

    s1 = ax2.scatter([o[0] for o in cobot.history_n_itemsets],
                     [o[1] for o in cobot.history_n_itemsets],
                     c='tab:gray', label=r'\#Feature Sets')

    legend1 = axs.legend(
        # handles=[l1, l2, l3, lcoverage],
        handles=[l1, l3],
        fontsize=11,  # bump legend text
        loc='lower left',
        bbox_to_anchor=(0, 1.02),
        ncol=2, frameon=False
    )
    axs.add_artist(legend1)

    legend2 = ax2.legend(
        handles=[s1, l4, l5],
        fontsize=11,  # bump legend text
        loc='lower right',
        bbox_to_anchor=(1, 1.02),
        ncol=2, frameon=False
    )
    ax2.add_artist(legend2)

    if fname is not None:
        print("saving figure...")
        _png = str(fname)[:-4] + '.png'
        plt.savefig(fname, bbox_inches='tight', format='pgf',
                    pad_inches=0.1,
                    bbox_extra_artists=(legend1, legend2))
        plt.savefig(_png, bbox_inches='tight', format='png',
                    pad_inches=0.1,
                    bbox_extra_artists=(legend1, legend2))
    # plt.show()
    plt.close()


def plot_everything(cobot, pfx=None):
    if pfx is None:
        __create_dir(Path('./plots'))
    else:
        __create_dir(Path(pfx))
    plot_diagnostics_history(cobot, pfx)
    global_umap2d_visualiztion(cobot, pfx)
    plot_history_2d_boxsystems(cobot, pfx)