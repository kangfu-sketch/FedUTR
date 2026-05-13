import copy

import torch
from engine import Engine
import os
import numpy as np

class CIFM(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(CIFM, self).__init__()
        self.linear = torch.nn.Linear(in_features, out_features)
        self.activation = torch.nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.linear(x)
        out = self.activation(out)
        out = out + residual  
        return out


class LAM(torch.nn.Module):

    def __init__(self, config):
        super(LAM, self).__init__()
        self.input_dim = config['latent_dim'] * 2
        self.hidden_dim = config['hidden_dim']
        self.hidden_num = config['hidden_num']

        # mlp for adapter
        self.layers = [torch.nn.Linear(self.input_dim, self.hidden_dim)]
        for _ in range(self.hidden_num):
            self.layers.append(torch.nn.ReLU(inplace=True))
            self.layers.append(torch.nn.Linear(self.hidden_dim, self.hidden_dim))
        self.layers.append(torch.nn.ReLU(inplace=True))
        self.layers.append(torch.nn.Linear(self.hidden_dim, 1))
        self.layers.append(torch.nn.Sigmoid())
        self.mlp = torch.nn.Sequential(*self.layers)


    def forward(self, local_params, server_params):
        delta_params = server_params - local_params
        inputs = torch.cat((local_params, delta_params), dim=-1)
        weights = self.mlp(inputs)
        # update embeddings
        self.delta_weight = weights[:, 0].unsqueeze(1)
        weighted_params = local_params + self.delta_weight * delta_params
        return weighted_params




class MLP(torch.nn.Module):
    def __init__(self, config, UniversalRepresentations):
        super(MLP, self).__init__()
        self.config = config
        self.num_items = config['num_items']
        self.latent_dim = config['latent_dim']
        word_embedding_dim = config['word_embedding_dim']

        self.round_id = 0

        self.lam = LAM(self.config)

        self.urm = torch.nn.Embedding(num_embeddings=self.num_items, embedding_dim=word_embedding_dim)

        self.urm.weight.data = UniversalRepresentations

        self.cifm = CIFM(in_features=word_embedding_dim, out_features=word_embedding_dim)
        self.ln = torch.nn.LayerNorm(word_embedding_dim)

        self.affine_output = torch.nn.Linear(in_features=word_embedding_dim, out_features=1)
        self.logistic = torch.nn.Sigmoid()

    def weight_lam(self, server_model_param):
        locals = copy.deepcopy(self.cifm.linear.weight.data.cuda())
        servers = copy.deepcopy(server_model_param['cifm.linear.weight'].data.cuda())
        return self.lam(locals, servers)

    def reset_embeddings(self, server_model_param):
        self.cifm.linear.weight.data = self.weight_lam(server_model_param)
        self.lam_weight = 1 - self.lam.delta_weight

    def lam_forward(self, item_indices, server_model_param):
        item_embeddings = self.urm(item_indices)
        self.lam_weights = self.weight_lam(server_model_param)
        relu = torch.nn.ReLU()
        item_embedding = relu(torch.matmul(item_embeddings, self.lam_weights.t()) + self.cifm.linear.bias) + item_embeddings
        item_embedding = self.ln(item_embedding)
        rating = self.affine_output(item_embedding)
        rating = self.logistic(rating)
        return rating

    def forward(self, item_indices):
        item_embedding = self.urm(item_indices)
        item_embedding = self.cifm(item_embedding)
        item_embedding = self.ln(item_embedding)
        rating = self.affine_output(item_embedding)
        rating = self.logistic(rating)
        return rating


class MLPEngine(Engine):
    def __init__(self, config, UniversalRepresentations):
        self.model = MLP(config, UniversalRepresentations)
        if config['use_cuda'] is True:
            self.model.cuda()
        super(MLPEngine, self).__init__(config)
        print(self.model)
        print(f"count_params:{self.count_params()}")
    def count_params(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
