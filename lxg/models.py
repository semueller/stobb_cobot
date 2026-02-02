import torch
from torch import nn

import numpy as np
from tqdm import tqdm

import enum

from copy import deepcopy

import weakconvexity.intensional.rectangles as wconv
from weakconvexity.intensional.rectangles import Vec, Rectangle as Rect, convert_lcbs_to_rules

class CoBoTExitCode(enum.Enum):
    SUCCESS = 0  # surrogate mapped sample successfully
    ATTRIBUTION_ERROR = 1  # observation was rejected because all attribution scores were negative
    NO_BOXES = 2  # sample couldn't be mapped because no box contained it (handled in _update)
    AMBIGUOUS = 3  # sample lies in two boxes; impossible with model returned from weakconvexity
    WRONG_LABEL = 4  # sample was mapped to an itemset and lies in a box, but the label of the box doesn't match black box prediction (handled in _update)
    ITEMSET_MISSING = 5  # local explainer mapped sample to a subspace previously not encountered (handled in _update)
    SUBSPACE_ERROR = 6  # samples of two different classes are mapped to the same subspace and occupy the same position, increase subspace size and rebuild surrogate completely on all stored observations (_handle_subspace_error)

class CoBoT:
    """
    Constructive Box Theorizer (CoBoT).

    CoBoT maintains an empirically adequate, rule-based surrogate for a fixed black-box classifier by
    incrementally integrating observations. Each observation consists of an input sample, the black-box
    predicted label, and local explanations in the form of attribution scores.
    Attributions are binarized into a feature subset ("itemset"); for each itemset CoBoT maintains a class-conditional
    box system (axis-aligned rectangles) used to produce rule-style explanations.

    Core API:
    - `_explain_sample(...)`: add/query a sample and (unless `no_update=True`) update the surrogate to
      restore adequacy when needed (missing itemset, uncovered sample, wrong label). Attribution scores and target label
      can be provided optionally, if not they are computed using stored callables.
    - `explain_samples(...)`: wraps `_explain_sample(...)` to provide batch-style interface where samples are processed
      in the order provided.
    Core functionality:
    - `_update(...)`: internal update procedure for the box system of an itemset.
    - `_handle_subspace_error(...)`: increases `k` and rebuilds from stored observations if different
      classes collide in the same projected subspace.

    Notes:
    - The observation base is stored in `samples`, `labels`, and `explanations` and is used for rebuilds.
    - Use `_deref_callables()` before serialization and `_set_callables(...)` after loading.
    """
    def __init__(self,
                 model_fn,
                 local_explainer_fn,
                 binarization_fn=None,
                 binarized_expl_to_itemset_fn=None,
                 n_classes=-1,
                 track_itemset_history=False,
                 k=2):

        self.model_fn = model_fn  # callable to black box, returning predicted label for a sample
        self.local_explainer = local_explainer_fn  # callable to local explanation method, returning explanation for one sample
        self.max_subspace_size = k  # maximal size of one box; may be increased automatically over time (see _handle_subspace_error)
        self.binarization_fn = self._get_default_binarization_fn() if binarization_fn is None else binarization_fn  # function that maps output of local_explainer to a set of integers (dimensions)
        self.binarized_explanations = None
        self.binarized_expl_to_itemset_fn = CoBoT._binarized_expl_itemset_id \
            if binarized_expl_to_itemset_fn is None else binarized_expl_to_itemset_fn
        self._track_itemset_history = track_itemset_history
        self.n_classes = n_classes
        self._init_attributes()  # inits

    def _init_attributes(self):
        #$ observation base = {samples, explanation, labels}
        self.samples = []
        self.explanations = []
        self.labels = []

        ## keeping track of the surrogate
        self._history_cobot = []  # versions of self useful for inspection and visualization
        self.itemsets = []  # each itemset will be a key in dicts for boxsystems, DNFs, support_idxs
        self.boxsystems = {} # k=itemset, val=boxsystem
        self.dnfclassifiers = {} # k=itemset, val= DNFClassifier
        self.subspace_history = {}

        # k=itemset, val=idxs of elements from self.samples in support of respective itemset
        # itemsetlevel support, NOT boxlevel support!
        self.support_idxs = {}

        self._n_boxes = 0
        self._n_updates = 0
        self._n_singletons = 0
        self.info = {}  # a dict to store anything in

        ## diagnostics
        self.history = []  # keeps track of CoBoTExitStatus for each sample; if ExitsStatus != SUCCESS then an update was performed in that step
        self.history_compression = []
        self.history_n_boxes = []
        self.history_n_singletons = []
        self.history_n_itemsets = []
        self.history_itemsets = {}

        # fields that store interim computations for easier access
        # save output of binarization_fn
        self.binarized_explanations = []
        # save transformation of binarization->itemset for each explanation
        self.explanations_itemsets = []

    def _deref_callables(self):
        # convenience, remove all callables before serialization
        self.model_fn = None
        self.local_explainer = None
        self.binarization_fn = None
        self.binarized_expl_to_itemset_fn = None

    def _set_callables(self, model_fn, local_explainer, binarization_fn=None, binarized_expl_to_itemset_fn=None):
        # convenience, set callables after loading a serialized cobot-object
        self.model_fn = model_fn
        self.local_explainer = local_explainer
        if binarization_fn is not None:
            self.binarization_fn = binarization_fn
        else:
            self.binarization_fn = self._get_default_binarization_fn()
        if binarized_expl_to_itemset_fn is not None:
            self.binarized_expl_to_itemset_fn = binarized_expl_to_itemset_fn
        else:
            self.binarized_expl_to_itemset_fn =  CoBoT._binarized_expl_itemset_id

    def get_n_boxes(self):
        return self._n_boxes

    def get_n_samples(self):
        return len(self.samples)

    def current_compression_rate(self):
        return 1 - (self.get_n_boxes() / self.get_n_samples())

    def get_n_updates(self):
        return self._n_updates

    def _recompute_n_updates(self):
        return len([i for i in self.history if i[0] != CoBoTExitCode.SUCCESS])

    def current_n_singletons(self):
        n = 0
        for i in self.itemsets:
            for b in self.boxsystems[i]:
                box = b[0]
                n += int(CoBoT.box_is_singleton(box))
        self._n_singletons = n
        return n

    @staticmethod
    def up_to_top_k_binarization_fn(attribution, k):
        """
        Binarize attribution map by selecting up to the top-k positive values per row.
        If a row has fewer than k positive values, selects all positive values.
        Returns a boolean array of the same shape as attribution.
        """
        if len(attribution.shape) == 1:
            attribution = np.expand_dims(attribution, axis=0)
        if k <= 0:
            raise ValueError("k must be a positive integer, not a cry for help.")

        # Initialize output
        binarized = np.zeros_like(attribution, dtype=bool)

        for i, row in enumerate(attribution):
            # Find indices of strictly positive values
            positive_indices = np.where(row > 0)[0]

            if positive_indices.size == 0:
                continue  # No positives, nothing to do here

            # Get the top-k (or fewer) positive values
            pos_values = row[positive_indices]
            top_k_idx_in_pos = np.argsort(pos_values)[-k:]
            selected_indices = positive_indices[top_k_idx_in_pos]

            binarized[i, selected_indices] = True

        return binarized

    def _get_default_binarization_fn(self):
        assert self.max_subspace_size
        return lambda a: self.up_to_top_k_binarization_fn(a, self.max_subspace_size)

    def convert_boxsystem_to_dnf(self, boxsystem, itemset):
        init_rulemodel = convert_lcbs_to_rules(self.n_classes, boxsystem)
        final_rules = []
        # map dimensions to itemset
        for class_rules in init_rulemodel:
            final_rules.append([])
            for term in class_rules:
                final_rules[-1].append([])
                for literal in term:
                    d, (l, r) = literal
                    d = itemset[d]
                    final_rules[-1][-1].append((d, (l, r)))
        dnf = DNFClassifier(final_rules)
        return dnf

    def _init_itemset_support_idxs(self, itemset):
        support_idxs = [idx for idx, val in enumerate(self.explanations_itemsets) if val == itemset]
        self.__update_d_k_v(self.support_idxs, itemset, support_idxs)

    @staticmethod
    def box_is_singleton(box) -> bool:
        # check is box is smaller than distance-tolerance between any two samples considered by WeakConvexity
        # -> if so, the box can only contain a single sample
        return all(abs(lb - ub) <= wconv._tau for lb, ub in zip(box.lower_bounds, box.upper_bounds))

    @staticmethod
    def _itemset_to_key(i):
        return tuple(sorted(i))

    def _calc_num_boxes(self):
        n_boxes = 0
        for itemset in self.itemsets:
            b = self.boxsystems[CoBoT._itemset_to_key(itemset)]
            n_boxes += len(b)
        self._n_boxes += n_boxes
        return n_boxes

    def __update_d_k_v(self, d, k, v):
        k = self._itemset_to_key(k)
        d.update({k: v})

    def _update(self, boxsystem, new_sample, new_label, mode:CoBoTExitCode, itemset):
        # Update procedure for surrogate, handles cases of CoBoTExitCode{ITEMSET_MISSING, NO_BOXES, WRONG_LABEL}
        # SUPPORT FOR ITEMSET IS FULLY TRACKED IN _explain_sample
        k_itemset = CoBoT._itemset_to_key(itemset)
        l_itemset = list(itemset)
        _history = deepcopy(self._history_cobot) # don't keep cobot object record in each cobot object
        _subsp_hist = deepcopy(self.subspace_history) # same as _history_cobot
        self._history_cobot = None
        self.subspace_history = None
        _old_self = deepcopy(self)
        _old_self._deref_callables()  # needed for pickling
        _history.append(_old_self)
        self.subspace_history = _subsp_hist
        self._history_cobot = _history
        new_sample = self.samples[-1]
        new_label = self.labels[-1]

        if mode == CoBoTExitCode.ITEMSET_MISSING:
            self.itemsets.append(CoBoT._itemset_to_key(itemset))
            self.history_n_itemsets.append((len(self.samples), len(self.itemsets)))
            self.__update_d_k_v(self.support_idxs, k_itemset, [])
            new_singleton_box = Rect.singleton(Vec(new_sample[l_itemset]))
            _l_boxsystem = [(new_singleton_box, wconv._tau, int(new_label))]

        elif mode == CoBoTExitCode.NO_BOXES:
            new_singleton_box = Rect.singleton(Vec(new_sample[l_itemset]))
            _l_boxsystem = list(boxsystem) + [(new_singleton_box, wconv._tau, int(new_label))]

        elif mode == CoBoTExitCode.WRONG_LABEL:
            wrong_box = None
            _l_boxsystem = list(self.boxsystems[k_itemset]) # get boxsystem as list
            for i, box  in enumerate(_l_boxsystem):
                if box[0].membership(Vec(new_sample[l_itemset])):
                    wrong_box = box
                    del _l_boxsystem[i] # remove faulty box from box system
                    break
            assert wrong_box is not None
            support_samples_itemset = [self.samples[s] for s in self.support_idxs[k_itemset]]
            support_samples_box = np.argwhere([wrong_box[0].membership(Vec(sample[l_itemset]))
                                        for sample in support_samples_itemset
                                       ]).reshape(-1) # get all samples that fell in the box
            _l_boxsystem.extend([
                (Rect.singleton(Vec(self.samples[idx][l_itemset])), wconv._tau,
                                    self.labels[idx]
                 )
                 for idx in np.array(self.support_idxs[k_itemset])[support_samples_box]
            ]) # add support_samples as singletons to boxsystem
        else:
            raise ValueError

        # constructs/updates boxsystem, merging singletons if possible
        new_boxes = wconv.classification_from_boxes(_l_boxsystem)
        new_dnf = self.convert_boxsystem_to_dnf(new_boxes, k_itemset)

        self.__update_d_k_v(self.boxsystems, k_itemset, new_boxes)  # update boxsystems dict
        self.__update_d_k_v(self.dnfclassifiers, k_itemset, new_dnf)  # update DNFClassifier dict
        # update counts and history
        self._n_updates += 1
        if boxsystem is not None:
            self._n_boxes -= len(boxsystem)
            self._n_singletons -= sum([int(CoBoT.box_is_singleton(b[0])) for b in boxsystem])
        self._n_boxes += len(new_boxes)
        assert self._n_boxes >= 0
        self.history_n_boxes.append(self._n_boxes)
        self.history_compression.append(self.current_compression_rate())
        self._n_singletons += sum([int(CoBoT.box_is_singleton(b[0])) for b in new_boxes])
        self.history_n_singletons.append(self._n_singletons)
        self.history.append(
            (len(self.samples), mode)
        )
        if self._track_itemset_history:
            try:
                self.history_itemsets[k_itemset].append(
                    (self.get_n_samples(), self.get_n_updates(), deepcopy(self.boxsystems[k_itemset]))
                     )
            except KeyError:
                self.history_itemsets[k_itemset] = []
                self.history_itemsets[k_itemset].append(
                    (self.get_n_samples(), self.get_n_updates(), deepcopy(self.boxsystems[k_itemset]))
                     )
        return


    @staticmethod
    def _binarized_expl_itemset_id(binary_expl):
        return np.argwhere(binary_expl).reshape(-1)

    def _expl_to_itemset(self, attr):
        # expexts a single attr -> shape == (d,)
        _binarized = self.binarization_fn(attr).reshape(-1)
        items = self.binarized_expl_to_itemset_fn(_binarized)
        return self._itemset_to_key(items)

    def _handle_subspace_error(self, sample, target, attribution):
        self.max_subspace_size += 1
        print(f"Increasing subspace size to {self.max_subspace_size}")
        if self.max_subspace_size > len(self.samples[0]):
            raise ValueError("unrecoverable, tried to increase max subspace size beyond data dimensionality")
        # re-initialize cobot and start over with saved data
        _old = deepcopy(self)

        self._init_attributes() # resets internal attributes, keeps info from original constructor
        _old._deref_callables()
        self.subspace_history[self.max_subspace_size-1] = _old
        print("rebuilding surrogate ..")
        _ = self.__fit(_old.samples, _old.labels, _old.explanations)
        print("done")

        return self._explain_sample(sample, target, attribution)

    def __fit(self, data, labels, attributions):
        ecs = []
        for d, l, a in tqdm(zip(data, labels, attributions), total=len(data)):
            ec = self._explain_sample(d, l, a)
            ecs.append(ec)
        return ecs

    def _explain_sample(self, sample, target=None, attribution=None,
                        _internal_call_after_update: CoBoTExitCode=None, no_update=False):

        if attribution is None:
            attribution = self.local_explainer(sample)
        if target is None:
            target = self.model_fn(sample)

        itemset = self._expl_to_itemset(attribution)
        if len(itemset) == 0:
            if no_update:
                return (CoBoTExitCode.ATTRIBUTION_ERROR, f"explanation was mapped to empty itemset.")
            self.history.append((len(self.samples), CoBoTExitCode.ATTRIBUTION_ERROR))
            return (CoBoTExitCode.ATTRIBUTION_ERROR, f"explanation was mapped to empty itemset.")
            # raise ValueError(f"explanation was mapped to empty itemset.")

        if _internal_call_after_update is None and not no_update: # ie this is the first call of _explain_sample where we are not coming from an _update or where no_update is True
            # sanity check:
            try:
                _si = sample.reshape(1, -1)[:, itemset].reshape(1,-1)
                supp = self.support_idxs[itemset]
                _d = [self.samples[s].reshape(1, -1)[:, itemset].reshape(1, -1) for s in supp]
                _y = [self.labels[s] for s in supp]
                for _c, (_di, _yi) in enumerate(zip(_d, _y)):
                    if all(_di[0] == _si[0]) and target != _yi: # sample collides with other sample in subspace that have different labels
                        # if all(self.samples[supp[_c]] == sample): # samples are identical in fully dimensional space and have different labels
                        #     raise ValueError("sample faulty, same sample different label detected")
                        print(f"CORNER CASE DETECTED, sample@{len(self.samples)+1} with sample {_c}\n")
                        print(f"CORNER CASE DETECTED, subspace = {itemset}\n")
                        print(f"CORNER CASE DETECTED, existing  sample = {self.samples[supp[_c]]} c = {_yi}\n new sample {sample}, c = {target}\n")
                        self.info[f"subspace_error"] = \
                            f"CORNER CASE DETECTED, sample@{len(self.samples)} with sample {supp[_c]}\n" +\
                            f"CORNER CASE DETECTED, subspace = {itemset}\n" +\
                            f"CORNER CASE DETECTED, existing  sample = {self.samples[supp[_c]]}, labeled = {_yi}\n\t new sample {sample}, labeled = {target}\n"
                        return self._handle_subspace_error(sample, target, attribution)
            except KeyError:
                pass

            self.samples = self.samples + [sample]
            self.labels = np.array(list(self.labels) + [target])
            self.explanations.append(attribution)
            self.explanations_itemsets.append(itemset)

        bool_itemset_was_missing = False
        if not _internal_call_after_update:
            try:
                if no_update: #
                    if not itemset in self.support_idxs.keys():
                        raise KeyError
                else:
                    self.support_idxs[itemset].append(len(self.samples)-1)
            except KeyError:
                bool_itemset_was_missing = True
                if no_update:
                    return (CoBoTExitCode.ITEMSET_MISSING, f"ITEMSET MISSING.")
                self._update(None, sample, target, CoBoTExitCode.ITEMSET_MISSING, itemset)
                self.support_idxs[itemset].append(len(self.samples) - 1)

        dnf = self.dnfclassifiers[itemset]
        expl = dnf.describe([sample])[0] # since we only describe a single sample we [0]

        labels = [c for c in range(len(expl))  if len(expl[c]) > 0 ]

        if _internal_call_after_update is not None: # we did make an update step but the sample falls into two boxes of different labels ->
            if len(labels) > 1:
                return CoBoTExitCode.SUBSPACE_ERROR

        if len(labels) == 0: # no boxes
            assert not bool_itemset_was_missing
            if no_update:
                return (CoBoTExitCode.NO_BOXES, f"NO FITTING BOX.")
            self._update(self.boxsystems[itemset], sample, target, CoBoTExitCode.NO_BOXES, itemset)
            return self._explain_sample(sample, target, attribution,
                                        _internal_call_after_update=CoBoTExitCode.NO_BOXES)

        if len(labels) > 1: # sanity check
            raise ValueError(f"{CoBoTExitCode.AMBIGUOUS}, ambiguous prediction, "
                             f"target {target} but got predicted classes {labels}, {expl}")

        # labels != 0 and labels <= 2 -> len(labels) == 1
        # print(f"target={target} v {labels}=labels")
        label = labels[0]


        if label != target: # update boxsystem
            assert not bool_itemset_was_missing
            if no_update:
                return (CoBoTExitCode.WRONG_LABEL, f"WRONG LABEL.")
            self._update(self.boxsystems[itemset], sample, target, CoBoTExitCode.WRONG_LABEL, itemset)
            return self._explain_sample(sample, target, attribution,
                                        _internal_call_after_update=CoBoTExitCode.WRONG_LABEL)

        if label == target: # yay
            if (not _internal_call_after_update and # we called _updated() from WRONG_LABEL/NO_BOX before
                    not bool_itemset_was_missing and # we _updated() because itemset was missing
                    not no_update): # we're only running inference
                self.history.append((len(self.samples), CoBoTExitCode.SUCCESS))
            return (CoBoTExitCode.SUCCESS,
                    f"rules match predicted class {target}", expl[label])


    def explain_samples(self, samples, labels=None, attributions=None):
        if labels is None:
            labels = [None]*len(samples)
        if attributions is None:
            attributions = [None]*len(samples)
        outs = []
        for s, l, a in zip(samples, labels, attributions):
            o = self._explain_sample(s, l, a)
            outs.append(o)
        return outs

    def _get_containing_box_and_boxsystem(self, sample, attribution=None, target=None):

        if attribution is None:
            attribution = self.local_explainer(sample)
        if target is None:
            target = self.model_fn(sample)

        # ensure sample is incorporated and update is performed
        _, _, containing_box = self._explain_sample(attribution, attribution=attribution, target=target)
        containing_box = containing_box[0]
        itemset = self._expl_to_itemset(attribution)
        dnf = self.dnfclassifiers[itemset]
        rules = dnf.rules
        # return box and box of smalles distance
        return containing_box, rules, target




########################################################

class DNFClassifier:
    '''
    Helper class to CoBoT that collects boxes within a single subspace and provides mapping logic from sample to box
    '''
    def __init__(self, rules: list[list[list[tuple]]], tie_break="first"):
        # rule format: dimension, interval -> tuple(dimension, tuple(lower_limit, upper_limit))
        self.n_classes = len(rules)
        self.rules = rules
        self.tie_break = tie_break
        assert (self.tie_break in
                ["first", "shortest", "longest", "random", "accuracy", "f1"])
        self.n_literals = self.__comp_n_literals()
        self.n_rules = self.__comp_n_rules()
        self._meta_information = None


    def __call__(self, samples):
        return self.predict(samples)

    def __iter__(self):
        self.current = -1
        return self

    def __next__(self):
        self.current += 1
        if self.current < self.n_classes:
            return self.rules[self.current]
        raise StopIteration

    def __getitem__(self, idx):
        # make class subscriptable
        return self.rules[idx]


    def __set_rules(self, new_rules):
        self.rules = deepcopy(new_rules)
        self.n_classes = len(self.rules)
        self.n_literals = self.__comp_n_literals()
        self.n_rules = self.__comp_n_rules()
        return

    def __comp_n_literals(self) -> int:
        n_literals = 0
        for c in range(self.n_classes):
            c_dnf = self.rules[c]
            n_literals += sum([len(term) for term in c_dnf])

        return n_literals

    def get_n_terms(self):
        return self.n_literals

    def __comp_n_rules(self):
        n_rules = 0
        for class_rules in self.rules:
            n_rules += len(class_rules)
        return n_rules

    def get_n_rules(self):
        return self.n_rules

    def get_relevant_dims(self):
        d = []
        for c in range(self.n_classes):
            c_dnf = self.rules[c]
            for term in c_dnf:
                for literal in term:
                    if literal[0] not in d:
                        d.append(literal[0])
        d = sorted(d)
        return d

    def __rule_match_sample(self, sample, rule):
        # DNF
        for clause in rule:
            matches = True
            for literal in clause:
                dim, (start, end) = literal
                # TODO, checking <= on both sides may 'connect' intervals from different terms but hasn't happened so
                #  far. what _has_ happened is that the data is such that min == max ..
                if not start <= sample[dim] <= end:
                    # clause cannot be fulfilled anymore
                    matches = False
                    break
            # if all literals are fulfilled, return True
            if matches:
                return True
        # no clause returned True, hence return False
        return False

    def __clause_match_sample(self, sample, clause):
        matches = True
        for literal in clause:
            try:
                dim, (start, end) = literal
            except ValueError:
                print(literal)
            # TODO, checking <= on both sides may 'connect' intervals from different terms but hasn't happened so
            #  far. what _has_ happened is that the data is such that min == max ..
            if not start <= sample[dim] <= end:
                # clause cannot be fulfilled anymore
                matches = False
                break
        # if all literals are fulfilled, return True
        return matches

    def __predict_sample(self, sample, explain=False):

        # if explain also return all applicable rules from predicted class

        if self.tie_break not in ["first", "random"] or explain:
            b_need_applicability_by_clause = True
        else:
            b_need_applicability_by_clause = False

        applicable = []
        applicable_by_clause = None
        if not b_need_applicability_by_clause:
            # use faster version
            for _class_rules in self.rules:
                #
                applicable.append(
                    self.__rule_match_sample(sample, _class_rules)
                )
        else:
            applicable_by_clause = []
            for _class_rules in self.rules:
                applicable_by_clause.append([])
                for clause in _class_rules:
                    applicable_by_clause[-1].append(self.__clause_match_sample(sample=sample, clause=clause))
                if np.any(applicable_by_clause[-1]):
                    applicable.append(1)
                else:
                    applicable.append(0)
            pass

        if b_need_applicability_by_clause:
            assert applicable_by_clause is not None

        if self.n_classes == 1:
            if not explain:
                return applicable[0]
            elif applicable[0]:
                c = self.rules[0]
                return (applicable[0], [c[i] for i, a in enumerate(applicable_by_clause[0]) if a])
            else:
                return (False, None)

        if not np.any(applicable):  # reject
            prediction = -1
        else:
            # if multiple, choose first class that matches
            prediction = np.argwhere(applicable).squeeze()
            if prediction.size == 1:  # only one class predicted
                prediction = prediction.item()

            elif self.tie_break == "first":
                prediction = prediction[0]

            elif self.tie_break == "accuracy":  # or f1
                _best_class, _best_acc = prediction[0], -1
                for p in prediction:
                    p_applicable = applicable_by_clause[p]
                    for i, a in enumerate(p_applicable):
                        if not a:
                            continue
                        r = self.rules[p][i]
                        acc = self.rule_performances[p][tuple(r)]['accuracy']
                        if acc > _best_acc:
                            _best_class, _best_acc = p, acc
                prediction = _best_class

            elif self.tie_break == "f1":  # or f1
                _best_class, _best_acc = prediction[0], -1
                for p in prediction:
                    p_applicable = applicable_by_clause[p]
                    for i, a in enumerate(p_applicable):
                        if not a:
                            continue
                        r = self.rules[p][i]
                        acc = self.rule_performances[p][set(r)]['f1']
                        if acc > _best_acc:
                            _best_class, _best_acc = p, acc
                prediction = _best_class

            elif self.tie_break == "shortest":
                # TODO: write __rule_match_sample function that returns
                #  indicating for each term in class DNF if it matches
                # shortest: choose class with fewest rules matching "shortest explanation"
                raise NotImplementedError
            elif self.tie_break == "longest":
                # longest: choose class with the most number of rules matching "most specific/ certain(?) expl"
                raise NotImplementedError
            elif self.tie_break == "random": # self.tie_break = "random":
                prediction = np.random.choice(prediction, 1).item()#prediction[0]
            else:
                raise ValueError

        if explain:
            if isinstance(prediction, int) and prediction == -1:
                return (-1, None)

            _applicable_terms = [self.rules[prediction][i] for i, a in enumerate(applicable_by_clause[prediction]) if a]
            prediction = (prediction, _applicable_terms)

        return prediction

    def predict(self, samples, explain=False):
        predictions = []
        for sample in samples:
            predictions.append(self.__predict_sample(sample, explain))
        if not explain:
            return np.array(predictions)
        else:
            return predictions

    def get_num_rules(self):
        n_rules = []
        for c in range(len(self.rules)):
            n_rules.append(len(self.rules[c]))
        return n_rules

    def __describe_sample(self, sample):
        # returns a list of lists of rules
        # index corresponds to class
        # each list holds all rules that were applicable from that class

        applicable_by_clause = []
        for c, _class_rules in enumerate(self.rules):
            applicable_by_clause.append([])
            for clause in _class_rules:
                if self.__clause_match_sample(sample=sample, clause=clause):
                    applicable_by_clause[-1].append(clause)
        return applicable_by_clause

    def describe(self, samples): # multiple samples
        dscriptions = []
        for sample in samples:
            dscriptions.append(self.__describe_sample(sample))
        return dscriptions


    def __literal_in_clause(self, literal, clause):
        for lc in clause:
            if literal[0] == lc[0]:
                if literal[1][0] >= lc[1][0] and literal[1][1] <= lc[1][1]:
                    return True
        return False

    def __clause_contained(self, clause1, clause2):
        for literal in clause1:
            if not self.__literal_in_clause(literal, clause2):
                return False
        return True

    def __dnf_contained(self, dnf1, dnf2):
        contained, diff = [], []
        for clause in dnf1:
            if np.any([self.__clause_contained(clause, clause2) for clause2 in dnf2]):
                contained.append(clause)
            else:
                diff.append(clause)
        return (contained, diff)

    def __contrast_classes(self, class1, class2):
        dnf1 = self.rules[class1]
        dnf2 = self.rules[class2]
        raise NotImplementedError

    def covers(self, sample):
        for cdnf in self.rules:
            for clause in cdnf:
                if self.__rule_match_sample(sample=sample, clause=clause):
                    return True
        return False

########################################################

def make_ff(shapes_layers, actfun_out=None):
    # shapes layers: output size layer is input size of next ..
    layers = [nn.Linear(s_in, s_out) for (s_in, s_out) in zip(shapes_layers[:-1], shapes_layers[1:])]
    actfun = nn.ReLU
    architecture = []
    for layer in layers:
        architecture.append(layer)
        architecture.append(actfun())
    architecture = architecture[:-1] # delete last actfun
    if actfun_out is not None:
        architecture.append(actfun())
    sequential = nn.Sequential(*architecture)
    return SimpleNet(sequential=sequential)

class SimpleNet(nn.Module):
    def __init__(self, sequential):
        super(SimpleNet, self).__init__()
        self.net = sequential
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.net(x)
        return x

    def predict_batch(self, x):
        pred = self.forward(x)
        return torch.argmax(pred, dim=1)

    def predict_batch_softmax(self, x):
        pred = self.forward(x)
        sm_pred = self.softmax(pred)
        return sm_pred


class SimpleTorchWrapper():
    '''
    wrapper class that maps basic functions of an sklearn api based model to torch.

    '''

    def __init__(self, sklearn_model):
        self.model = sklearn_model
        self.inference_fn = self.model.predict_proba
        self.training = False
        self.device = 'cpu'


    # helper
    def __cast_input(self, X):
        try:
            X_np = X.detach().cpu().numpy()
        except AttributeError:
            X_np = np.array(X)
        return X_np

    # prediction wrapper
    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        # take torch tensor/ numpy array and return
        X_np = self.__cast_input(X)
        y = self.inference_fn(X_np)
        y_tensor = torch.tensor(y)
        return y_tensor

    def predict_batch(self, x):
        _X = self.__cast_input(x)
        pred = self.model.predict(x)
        pred = torch.tensor(pred)
        return pred

    # dummy functions
    def eval(self):
        return

    def to(self, device):
        return self

    def parameters(self):
        return iter([self.model])

    def train(self, b):
        return None