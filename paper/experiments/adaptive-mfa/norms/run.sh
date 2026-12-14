cd mfa_adaptive_faiss

python3 tensor_norms.py 0
python3 tensor_norms.py 1
python3 tensor_norms.py 119
python3 tensor_norms.py 120
python3 tensor_norms.py 239
python3 tensor_norms.py 240

python3 timestep_norm.py 0
python3 timestep_norm.py 1
python3 timestep_norm.py 119
python3 timestep_norm.py 120
python3 timestep_norm.py 239
python3 timestep_norm.py 240

python3 timestep_similarity.py 0 1
python3 timestep_similarity.py 119 120
python3 timestep_similarity.py 239 240
python3 timestep_similarity.py 0 120
python3 timestep_similarity.py 120 240
python3 timestep_similarity.py 0 240

