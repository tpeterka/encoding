cd simple_faiss

python3 train.py 0
python3 train.py 1
python3 train.py 119
python3 train.py 120
python3 train.py 239
python3 train.py 240

python3 vector_db.py 0
python3 vector_db.py 1
python3 vector_db.py 119
python3 vector_db.py 120
python3 vector_db.py 239
python3 vector_db.py 240

python3 patch_similarity 0 1
python3 patch_similarity 119 120
python3 patch_similarity 239 240
python3 patch_similarity 0 119
python3 patch_similarity 120 240
python3 patch_similarity 0 240
