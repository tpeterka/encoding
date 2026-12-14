cd mfa_faiss

# 32X compression
python3 concat_vector_db.py --infile ../data/argon_bubble/mfa/0-64x64x128-approx.mfa
python3 concat_vector_db.py --infile ../data/argon_bubble/mfa/1-64x64x128-approx.mfa
python3 concat_vector_db.py --infile ../data/argon_bubble/mfa/119-64x64x128-approx.mfa
python3 concat_vector_db.py --infile ../data/argon_bubble/mfa/120-64x64x128-approx.mfa
python3 concat_vector_db.py --infile ../data/argon_bubble/mfa/239-64x64x128-approx.mfa
python3 concat_vector_db.py --infile ../data/argon_bubble/mfa/240-64x64x128-approx.mfa

# 256X compression
python3 concat_vector_db.py --infile ../data/argon_bubble/mfa/0-32x32x64-approx.mfa
python3 concat_vector_db.py --infile ../data/argon_bubble/mfa/1-32x32x64-approx.mfa
python3 concat_vector_db.py --infile ../data/argon_bubble/mfa/119-32x32x64-approx.mfa
python3 concat_vector_db.py --infile ../data/argon_bubble/mfa/120-32x32x64-approx.mfa
python3 concat_vector_db.py --infile ../data/argon_bubble/mfa/239-32x32x64-approx.mfa
python3 concat_vector_db.py --infile ../data/argon_bubble/mfa/240-32x32x64-approx.mfa

# 32X compression
python3 patch_similarity.py 0 1 --resolution 64x64x128 --mode concat
python3 patch_similarity.py 119 120 --resolution 64x64x128 --mode concat
python3 patch_similarity.py 239 240 --resolution 64x64x128 --mode concat
python3 patch_similarity.py 0 119 --resolution 64x64x128 --mode concat
python3 patch_similarity.py 120 240 --resolution 64x64x128 --mode concat
python3 patch_similarity.py 0 240 --resolution 64x64x128 --mode concat

# 256X compression
python3 patch_similarity.py 0 1 --resolution 32x32x64 --mode concat
python3 patch_similarity.py 119 120 --resolution 32x32x64 --mode concat
python3 patch_similarity.py 239 240 --resolution 32x32x64 --mode concat
python3 patch_similarity.py 0 119 --resolution 32x32x64 --mode concat
python3 patch_similarity.py 120 240 --resolution 32x32x64 --mode concat
python3 patch_similarity.py 0 240 --resolution 32x32x64 --mode concat

