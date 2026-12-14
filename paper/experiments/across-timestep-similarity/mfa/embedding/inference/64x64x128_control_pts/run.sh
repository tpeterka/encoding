cd mfa_faiss

# patch size 4x4x4, vector dim 32

python3 embed_vector_db.py \
--patch-x 4 --patch-y 4 --patch-z 4 \
--infile ../data/argon_bubble/mfa/0-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_4x4x4_32.pt

python3 embed_vector_db.py \
--patch-x 4 --patch-y 4 --patch-z 4 \
--infile ../data/argon_bubble/mfa/1-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_4x4x4_32.pt

python3 embed_vector_db.py \
--patch-x 4 --patch-y 4 --patch-z 4 \
--infile ../data/argon_bubble/mfa/119-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_4x4x4_32.pt

python3 embed_vector_db.py \
--patch-x 4 --patch-y 4 --patch-z 4 \
--infile ../data/argon_bubble/mfa/120-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_4x4x4_32.pt

python3 embed_vector_db.py \
--patch-x 4 --patch-y 4 --patch-z 4 \
--infile ../data/argon_bubble/mfa/239-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_4x4x4_32.pt

python3 embed_vector_db.py \
--patch-x 4 --patch-y 4 --patch-z 4 \
--infile ../data/argon_bubble/mfa/240-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_4x4x4_32.pt

python3 patch_similarity.py 0 1 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 119 120 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 239 240 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 0 119 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 120 240 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 0 240 --resolution 64x64x128 --mode embed

# patch size 6x6x6, vector dim 128

python3 embed_vector_db.py \
--patch-x 6 --patch-y 6 --patch-z 6 \
--infile ../data/argon_bubble/mfa/0-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_6x6x6_128.pt

python3 embed_vector_db.py \
--patch-x 6 --patch-y 6 --patch-z 6 \
--infile ../data/argon_bubble/mfa/1-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_6x6x6_128.pt

python3 embed_vector_db.py \
--patch-x 6 --patch-y 6 --patch-z 6 \
--infile ../data/argon_bubble/mfa/119-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_6x6x6_128.pt

python3 embed_vector_db.py \
--patch-x 6 --patch-y 6 --patch-z 6 \
--infile ../data/argon_bubble/mfa/120-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_6x6x6_128.pt

python3 embed_vector_db.py \
--patch-x 6 --patch-y 6 --patch-z 6 \
--infile ../data/argon_bubble/mfa/239-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_6x6x6_128.pt

python3 embed_vector_db.py \
--patch-x 6 --patch-y 6 --patch-z 6 \
--infile ../data/argon_bubble/mfa/240-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_6x6x6_128.pt

python3 patch_similarity.py 0 1 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 119 120 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 239 240 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 0 119 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 120 240 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 0 240 --resolution 64x64x128 --mode embed

# patch size 8x8x8, vector dim 256

python3 embed_vector_db.py \
--patch-x 8 --patch-y 8 --patch-z 8 \
--infile ../data/argon_bubble/mfa/0-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_8x8x8_256.pt

python3 embed_vector_db.py \
--patch-x 8 --patch-y 8 --patch-z 8 \
--infile ../data/argon_bubble/mfa/1-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_8x8x8_256.pt

python3 embed_vector_db.py \
--patch-x 8 --patch-y 8 --patch-z 8 \
--infile ../data/argon_bubble/mfa/119-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_8x8x8_256.pt

python3 embed_vector_db.py \
--patch-x 8 --patch-y 8 --patch-z 8 \
--infile ../data/argon_bubble/mfa/120-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_8x8x8_256.pt

python3 embed_vector_db.py \
--patch-x 8 --patch-y 8 --patch-z 8 \
--infile ../data/argon_bubble/mfa/239-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_8x8x8_256.pt

python3 embed_vector_db.py \
--patch-x 8 --patch-y 8 --patch-z 8 \
--infile ../data/argon_bubble/mfa/240-64x64x128-approx.mfa \
--encoder-ckpt output/mfa_patch_autoencoder_64x64x128_8x8x8_256.pt

python3 patch_similarity.py 0 1 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 119 120 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 239 240 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 0 119 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 120 240 --resolution 64x64x128 --mode embed
python3 patch_similarity.py 0 240 --resolution 64x64x128 --mode embed

