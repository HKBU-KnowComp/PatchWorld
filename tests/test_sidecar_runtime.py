import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from patchworld.belief_residual import BeliefExecutableResidualWorldModel, BeliefSignatureBucket


class ToyModel:
    def predict_belief(self, belief, action):
        return dict(belief)

    def abstract_belief_key(self, belief, action):
        return action


PATCH = '''
class GeneratedBeliefPatch:
    def guard(self, belief, action, next_belief):
        return action == 'open'

    def apply_belief(self, belief, action, next_belief):
        return dict(next_belief, door='open')
'''


def test_sidecar_predictions_in_four_workers(tmp_path):
    # Only 17/20 votes qualify for a consensus override; 16/20 must not.
    buckets = {key: BeliefSignatureBucket(count=20, delta_votes={'s': n},
                                           delta_payloads={'s': {'motion': 'stopped'}})
               for key, n in [('turn', 16), ('halt', 17)]}
    wm = BeliefExecutableResidualWorldModel(ToyModel(), exact_belief_stats=buckets, patch_sources=[PATCH])
    path = tmp_path / 'sidecar.json'
    wm.save_sidecar(path)
    actions = ['open', 'turn', 'halt']
    expected = [{'door': 'open'}, {}, {'motion': 'stopped'}]
    assert [wm.predict_belief({}, a) for a in actions] == expected
    barrier = threading.Barrier(4, timeout=10)

    def run(_):
        model = wm.load_sidecar(ToyModel(), path)
        barrier.wait()
        assert [model.predict_belief({}, a) for a in actions] == expected
        rt = model.residual_stats['runtime']
        return rt['executable_patch_hits'], rt['consensus_delta_hits'], rt['patch_exceptions']

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(run, range(4))) == [(1, 1, 0)] * 4


def test_lossy_legacy_sidecar_requires_regeneration(tmp_path):
    path = tmp_path / 'sidecar.json'
    path.write_text('{"version": "belief_residual_v2"}')
    with pytest.raises(ValueError, match='regenerate'):
        BeliefExecutableResidualWorldModel.load_sidecar(ToyModel(), path)
