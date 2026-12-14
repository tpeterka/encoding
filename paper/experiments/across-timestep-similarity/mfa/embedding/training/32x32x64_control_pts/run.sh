cd mfa_faiss

# vector dim 8, patch size 4x4x4
python3 train_patch_autoencoder.py --latent-dim 8 --patch-x 4 --patch-y 4 --patch-z 4 \
--infile ../data/argon_bubble/mfa/0-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/10-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/20-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/30-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/40-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/50-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/60-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/70-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/80-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/90-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/100-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/110-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/120-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/130-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/140-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/150-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/160-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/170-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/180-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/190-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/200-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/210-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/220-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/230-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/240-32x32x64-approx.mfa
mv output/mfa_patch_autoencoder.pt output/mfa_patch_autoencoder_32x32x64_4x4x4_8.pt

# vector dim 16, patch size 4x4x4
python3 train_patch_autoencoder.py --latent-dim 16 --patch-x 4 --patch-y 4 --patch-z 4 \
--infile ../data/argon_bubble/mfa/0-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/10-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/20-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/30-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/40-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/50-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/60-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/70-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/80-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/90-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/100-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/110-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/120-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/130-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/140-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/150-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/160-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/170-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/180-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/190-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/200-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/210-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/220-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/230-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/240-32x32x64-approx.mfa
mv output/mfa_patch_autoencoder.pt output/mfa_patch_autoencoder_32x32x64_4x4x4_16.pt

# vector dim 32, patch size 4x4x4
python3 train_patch_autoencoder.py --latent-dim 32 --patch-x 4 --patch-y 4 --patch-z 4 \
--infile ../data/argon_bubble/mfa/0-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/10-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/20-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/30-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/40-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/50-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/60-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/70-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/80-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/90-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/100-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/110-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/120-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/130-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/140-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/150-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/160-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/170-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/180-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/190-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/200-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/210-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/220-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/230-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/240-32x32x64-approx.mfa
mv output/mfa_patch_autoencoder.pt output/mfa_patch_autoencoder_32x32x64_4x4x4_32.pt

# vector dim 32, patch size 6x6x6
python3 train_patch_autoencoder.py --latent-dim 32 --patch-x 6 --patch-y 6 --patch-z 6 \
--infile ../data/argon_bubble/mfa/0-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/10-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/20-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/30-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/40-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/50-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/60-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/70-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/80-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/90-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/100-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/110-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/120-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/130-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/140-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/150-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/160-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/170-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/180-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/190-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/200-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/210-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/220-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/230-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/240-32x32x64-approx.mfa
mv output/mfa_patch_autoencoder.pt output/mfa_patch_autoencoder_32x32x64_6x6x6_32.pt

# vector dim 64, patch size 6x6x6
python3 train_patch_autoencoder.py --latent-dim 64 --patch-x 6 --patch-y 6 --patch-z 6 \
--infile ../data/argon_bubble/mfa/0-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/10-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/20-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/30-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/40-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/50-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/60-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/70-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/80-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/90-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/100-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/110-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/120-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/130-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/140-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/150-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/160-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/170-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/180-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/190-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/200-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/210-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/220-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/230-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/240-32x32x64-approx.mfa
mv output/mfa_patch_autoencoder.pt output/mfa_patch_autoencoder_32x32x64_6x6x6_64.pt

# vector dim 128, patch size 6x6x6
python3 train_patch_autoencoder.py --latent-dim 128 --patch-x 6 --patch-y 6 --patch-z 6 \
--infile ../data/argon_bubble/mfa/0-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/10-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/20-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/30-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/40-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/50-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/60-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/70-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/80-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/90-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/100-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/110-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/120-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/130-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/140-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/150-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/160-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/170-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/180-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/190-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/200-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/210-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/220-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/230-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/240-32x32x64-approx.mfa
mv output/mfa_patch_autoencoder.pt output/mfa_patch_autoencoder_32x32x64_6x6x6_128.pt

# vector dim 64, patch size 8x8x8
python3 train_patch_autoencoder.py --latent-dim 64 --patch-x 8 --patch-y 8 --patch-z 8 \
--infile ../data/argon_bubble/mfa/0-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/10-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/20-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/30-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/40-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/50-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/60-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/70-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/80-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/90-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/100-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/110-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/120-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/130-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/140-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/150-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/160-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/170-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/180-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/190-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/200-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/210-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/220-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/230-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/240-32x32x64-approx.mfa
mv output/mfa_patch_autoencoder.pt output/mfa_patch_autoencoder_32x32x64_8x8x8_64.pt

# vector dim 128, patch size 8x8x8
python3 train_patch_autoencoder.py --latent-dim 128 --patch-x 8 --patch-y 8 --patch-z 8 \
--infile ../data/argon_bubble/mfa/0-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/10-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/20-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/30-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/40-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/50-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/60-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/70-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/80-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/90-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/100-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/110-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/120-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/130-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/140-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/150-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/160-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/170-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/180-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/190-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/200-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/210-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/220-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/230-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/240-32x32x64-approx.mfa
mv output/mfa_patch_autoencoder.pt output/mfa_patch_autoencoder_32x32x64_8x8x8_128.pt

# vector dim 256, patch size 8x8x8
python3 train_patch_autoencoder.py --latent-dim 256 --patch-x 8 --patch-y 8 --patch-z 8 \
--infile ../data/argon_bubble/mfa/0-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/10-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/20-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/30-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/40-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/50-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/60-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/70-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/80-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/90-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/100-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/110-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/120-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/130-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/140-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/150-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/160-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/170-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/180-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/190-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/200-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/210-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/220-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/230-32x32x64-approx.mfa \
--infile ../data/argon_bubble/mfa/240-32x32x64-approx.mfa
mv output/mfa_patch_autoencoder.pt output/mfa_patch_autoencoder_32x32x64_8x8x8_256.pt
