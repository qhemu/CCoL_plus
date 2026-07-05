from typing import Dict
import torch
import torch.nn as nn
from ccolplus.model.common.module_attr_mixin import ModuleAttrMixin
from ccolplus.model.common.normalizer import LinearNormalizer

class BasePolicy(ModuleAttrMixin):

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        raise NotImplementedError()

    def reset(self):
        pass

    def set_normalizer(self, normalizer: LinearNormalizer):
        raise NotImplementedError()
