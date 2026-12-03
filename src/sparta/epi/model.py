"""SPARTA-EPI residual head and the two trainable projections of its backbone."""

from copy import deepcopy
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

VECTOR_WIDTH = 256
SCALAR_START = 4 * VECTOR_WIDTH
N_SCALARS = 18


class EPIHead(nn.Module):
    """Add a learned correction to the fold-specific logistic baseline."""

    def __init__(self):
        super().__init__()
        self.local = nn.Linear(256, 16)
        self.context = nn.Linear(256, 16)
        # Initialize the 16 original scalar inputs and both encodings exactly as
        # in the reference fit; both additional measured-Hi-C weights start at zero.
        self.net = nn.Sequential(nn.Linear(144, 32), nn.GELU(), nn.Dropout(0.2), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        old = self.net[0]
        with torch.random.fork_rng(devices=[]):
            expanded = nn.Linear(146, 32)
        with torch.no_grad():
            expanded.weight[:, :144].copy_(old.weight)
            expanded.weight[:, 144:].zero_()
            expanded.bias.copy_(old.bias)
        self.net[0] = expanded

    @staticmethod
    def encode(enhancer, promoter, projection):
        u = F.gelu(projection(enhancer))
        v = F.gelu(projection(promoter))
        return torch.cat((u, v, u * v, (u - v).abs()), dim=1)

    def forward(self, inputs):
        local = self.encode(inputs[:, :256], inputs[:, 256:512], self.local)
        context = self.encode(inputs[:, 512:768], inputs[:, 768:1024], self.context)
        return self.net(torch.cat((local, context, inputs[:, SCALAR_START:]), dim=1)).squeeze(-1)


class LoRALinear(nn.Module):
    """Rank-four, unit-scaled update that preserves the original linear map at initialization."""

    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(4, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, 4))
        nn.init.kaiming_uniform_(self.A, a=sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B)


class AdapterBackbone(nn.Module):
    """Recompute adapted context and the original targets from cached, frozen prefixes."""

    def __init__(self, original):
        super().__init__()
        self.physics = deepcopy(original.physics_based_transformer).requires_grad_(False).eval()
        self.phi = deepcopy(original.regulatory_potential_head).requires_grad_(False).eval()
        self.alpha = deepcopy(original.biochemical_affinity_head).requires_grad_(False).eval()
        self.basal = deepcopy(original.basal_expression_head).requires_grad_(False).eval()
        temperature = original.log_interaction_temperature.detach().exp().clamp_min(1e-3)
        self.register_buffer("temperature", temperature.clone())
        block = self.physics.layers[2]
        block.query_projection = LoRALinear(block.query_projection)
        block.value_projection = LoRALinear(block.value_projection)

    def adapter_parameters(self):
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def adapter_state(self):
        return {name: param.detach().cpu().clone() for name, param in self.named_parameters() if param.requires_grad}

    @torch.no_grad()
    def load_adapter(self, state):
        if set(state) != set(self.adapter_state()):
            raise ValueError("Incompatible SPARTA-EPI adapter checkpoint")
        for key, param in self.named_parameters():
            if key in state:
                param.copy_(state[key])

    def forward(self, batch):
        h, prefix = batch["h"], batch["prefix"]
        coordinates, valid = batch["coords"], batch["mask"]
        path, _ = self.physics.path_insulation_head(h, node_mask=valid)
        pairs = valid[:, :, None] & valid[:, None, :]
        distance = self.physics.distance_decay_force(coordinates) * pairs
        z = self.physics.layers[2](prefix, distance, path, node_mask=valid)
        # Only the structural head from block four is used in the retention loss.
        last = self.physics.layers[3]
        normalized = last.attention_norm(z)
        n_genes, n_nodes, _ = z.shape
        head_shape = (n_genes, n_nodes, last.number_of_heads, last.head_dim)
        head_index = self.physics.structural_head_index
        q = last.query_projection(normalized).view(head_shape).transpose(1, 2)[:, head_index]
        k = last.key_projection(normalized).view(head_shape).transpose(1, 2)[:, head_index]
        energy = (
            F.softplus(last.raw_loop_weight) * (q @ k.transpose(1, 2)) * last.scale
            + F.softplus(last.raw_distance_weight) * distance
            - F.softplus(last.raw_insulation_weight) * path
            + last.base_contact_energy
        )
        energy = energy.masked_fill(~valid[:, None, :], -1e9)
        energy = 0.5 * (energy + energy.transpose(1, 2)) * pairs
        rows = torch.arange(n_genes, device=h.device)
        promoter = batch["promoter"]
        phi = self.phi(h) * valid
        alpha = self.alpha(h, promoter, node_mask=valid)
        probability = torch.sigmoid(energy / self.temperature)[rows, promoter] * valid
        distal = valid.clone()
        distal[rows, promoter] = False
        expression = self.basal(h[rows, promoter]) + (phi * alpha * probability * distal).sum(1)
        return z, energy, expression
