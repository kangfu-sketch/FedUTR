# FedUTR: Federated Recommendation with Augmented Universal Textual Representation for Sparse Interaction Scenarios.
Official implementation of the FedUTR framework. 
[paper] https://arxiv.org/abs/2604.07351

# Dataset
The dataset is available at https://github.com/westlake-repl/NineRec. 

The pre-trained BERT model can be download from:
- https://huggingface.co/google-bert/bert-base-uncased
- https://huggingface.co/prajjwal1.

# Run

Before using the code, please download the dataset and the pre-trained BERT model, and put them in the same folder as the code. 

project/ \
├── data/ \
│   └─ KU/ \
│   │ └─ ratings.dat \
│   │ └─ cls_embeddings_[word_embedding_dim].npy \
├── foundation_model/ \
│   │ └─ bert/ \
├   │ │ └─ bert-base-uncased/ \
└── train.py

Run  "/foundation_model/BERT_encoders.py" to extract the initial textual representation for items. The extracted embeddings should be saved as 
```bash 
./data/{config["dataset"]}/cls_embeddings_{config["word_embedding_dim"]}.npy, 
```
where word_embedding_dim denotes dimension of item embeddings.

# Usage
```shell
python train.py --device_id 0 --dataset KU --lr 1e-1 --lr_cifm 5e-1 --latent_dim 32 --word_embedding_dim 32 --num_round 100 --clients_sample_ratio 1 --l2_regularization 1e-6
```

For the Food, Dance and Movie datasets, we recommend setting `l2_regularization=1e-1`.

# Citation
If you find this code useful in your research, please consider citing our paper:
```
@misc{fu2026fedutr,
    title={FedUTR: Federated Recommendation with Augmented Universal Textual Representation for Sparse Interaction Scenarios}, 
    author={Kang Fu and Honglei Zhang and Zikai Zhang and Jundong Chen and Xin Zhou and Zhiqi Shen and Dusit Niyato and Yidong Li},
    year={2026},
    eprint={2604.07351},
    archivePrefix={arXiv},
    primaryClass={cs.IR},
    url={https://arxiv.org/abs/2604.07351}, 
}
```

# Acknowledgement
We thank the authors of [PFedRec](https://github.com/Zhangcx19/IJCAI-23-PFedRec) for providing the code of federated recommendation.