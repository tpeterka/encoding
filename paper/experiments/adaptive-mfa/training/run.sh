cd mfa_adaptive_faiss

# vector dim 32, patch size 4x4x4
python3 train_patch_autoencoder.py --latent-dim 32 --patch-x 4 --patch-y 4 --patch-z 4 \
--infile ../data/argon_bubble/mfa/0-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/10-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/20-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/30-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/40-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/50-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/60-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/70-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/80-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/90-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/100-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/110-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/120-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/130-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/140-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/150-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/160-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/170-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/180-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/190-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/200-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/210-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/220-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/230-adaptive-approx.mfa \
--infile ../data/argon_bubble/mfa/240-adaptive-approx.mfa
