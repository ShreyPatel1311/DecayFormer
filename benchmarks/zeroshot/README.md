# Cross dataset evaluation

Converts WZU and Klick et al. to BatteryLife format and evaluates the fold models on them; no target data is
used for training or selection. DecayFormer, IC2ML and CPMLP weights come from the released model repository.
The raw external data is read from the repo named by `HF_DATA_REPO` and is not redistributed here.
