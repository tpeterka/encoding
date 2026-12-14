cd mfa_adaptive_faiss

python3 embed_vector_db.py \
--infile ../data/argon_bubble/mfa/0-adaptive-approx.mfa \
--encoder-ckpt output/mfa_adaptive_patch_autoencoder_4x4x4_32.pt

python3 embed_vector_db.py \
--infile ../data/argon_bubble/mfa/1-adaptive-approx.mfa \
--encoder-ckpt output/mfa_adaptive_patch_autoencoder_4x4x4_32.pt

python3 embed_vector_db.py \
--infile ../data/argon_bubble/mfa/119-adaptive-approx.mfa \
--encoder-ckpt output/mfa_adaptive_patch_autoencoder_4x4x4_32.pt

python3 embed_vector_db.py \
--infile ../data/argon_bubble/mfa/120-adaptive-approx.mfa \
--encoder-ckpt output/mfa_adaptive_patch_autoencoder_4x4x4_32.pt

python3 embed_vector_db.py \
--infile ../data/argon_bubble/mfa/239-adaptive-approx.mfa \
--encoder-ckpt output/mfa_adaptive_patch_autoencoder_4x4x4_32.pt

python3 embed_vector_db.py \
--infile ../data/argon_bubble/mfa/240-adaptive-approx.mfa \
--encoder-ckpt output/mfa_adaptive_patch_autoencoder_4x4x4_32.pt


