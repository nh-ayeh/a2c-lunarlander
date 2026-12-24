# a2c-lunarlanderA2C on LunarLander-v3 (PyTorch)

Advantage Actor-Critic (A2C) agent that learns to land the spacecraft in Gymnasium's LunarLander-v3. Actor (policy) and critic (value function) are separate MLPs trained jointly with one loss and one optimizer. Everything is implemented in PyTorch; Gymnasium is used only to create the environment.

Method
8 parallel environments, 16-step rollouts (batch of 128 transitions per update)
Generalized Advantage Estimation (gamma = 0.995, lambda = 0.95), normalized advantages
Loss = policy loss + 0.5 * value loss - 0.005 * entropy
Adam (lr 3e-4, linear decay), gradient clipping 0.5, reward scaling 0.01 (training only)
Time-limit truncation is bootstrapped with the value of the final state
Every 20k steps: greedy evaluation on held-out seeds; the best model is checkpointed
Optional rollback to the best checkpoint (and halved learning rate) after a collapse. Checkpoint selection and rollback are additions on top of plain A2C.
Final test on 100 fresh episodes (separate seeds) for both the best and the final model
Setup

Box2D must be installed. A conda environment is the easiest way:

bash
conda create -n a2c_lunar python=3.11
conda activate a2c_lunar
conda install -c conda-forge swig box2d-py
pip install torch numpy matplotlib pandas pillow gymnasium

Alternatively: pip install -r requirements.txt.

Run
bash
python a2c_lunarlander.py

Switches at the top of the script: RUN_TRAIN, RUN_EVAL, SHOW_PLOTS, SAVE_TO_DRIVE (Google Colab only). Hyperparameters and the seed list are in the cfg block.

Outputs (folder results_v4/)

model_seed*_best.pt, model_seed*.pt, logs_seed*.csv, evals_seed*.csv, training_curves.png, eval_metrics.csv, eval_returns.png, landing_seed*_best.gif, landing_sequence_seed*_best.png, demo_notes.txt.

The landing GIFs are chosen from up to 60 test episodes; the real performance is given by eval_metrics.csv (100 episodes per model).

Notes

Results vary a lot between seeds, which is typical for A2C on this task. Report all seeds, not only the best one.
