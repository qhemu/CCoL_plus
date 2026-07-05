from typing import Dict
import torch
import torch.nn as nn
from diffusion_policy_3d.model.common.module_attr_mixin import ModuleAttrMixin
from diffusion_policy_3d.model.common.normalizer import LinearNormalizer

class BasePolicy(ModuleAttrMixin):

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        raise NotImplementedError()

    def reset(self):
        pass

    def set_normalizer(self, normalizer: LinearNormalizer):
        raise NotImplementedError()
