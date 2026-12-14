cd mfa_faiss

# patch size is whatever was used to index the vector database

# compute patch similarity wrt corner reference point
python3 space_patch_similarity.py 0 --resolution 64x64x128 --reference-point 0,0,0,0 --mode embed
python3 space_patch_similarity.py 1 --resolution 64x64x128 --reference-point 0,0,0,0 --mode embed
python3 space_patch_similarity.py 119 --resolution 64x64x128 --reference-point 0,0,0,0 --mode embed
python3 space_patch_similarity.py 120 --resolution 64x64x128 --reference-point 0,0,0,0 --mode embed
python3 space_patch_similarity.py 239 --resolution 64x64x128 --reference-point 0,0,0,0 --mode embed
python3 space_patch_similarity.py 240 --resolution 64x64x128 --reference-point 0,0,0,0 --mode embed

# or compute patch similarity wrt center reference point
python3 space_patch_similarity.py 0 --resolution 64x64x128 --reference-point 0,32,32,64 --mode embed
python3 space_patch_similarity.py 1 --resolution 64x64x128 --reference-point 0,32,32,64 --mode embed
python3 space_patch_similarity.py 119 --resolution 64x64x128 --reference-point 0,32,32,64 --mode embed
python3 space_patch_similarity.py 120 --resolution 64x64x128 --reference-point 0,32,32,64 --mode embed
python3 space_patch_similarity.py 239 --resolution 64x64x128 --reference-point 0,32,32,64 --mode embed
python3 space_patch_similarity.py 240 --resolution 64x64x128 --reference-point 0,32,32,64 --mode embed

# convert patch similarity volumes to vtk
python3 space_patch_similarity_to_vtk.py output/mfa_space_patch_latent_distances_0-64x64x128-approx.npz
python3 space_patch_similarity_to_vtk.py output/mfa_space_patch_latent_distances_1-64x64x128-approx.npz
python3 space_patch_similarity_to_vtk.py output/mfa_space_patch_latent_distances_119-64x64x128-approx.npz
python3 space_patch_similarity_to_vtk.py output/mfa_space_patch_latent_distances_120-64x64x128-approx.npz
python3 space_patch_similarity_to_vtk.py output/mfa_space_patch_latent_distances_239-64x64x128-approx.npz
python3 space_patch_similarity_to_vtk.py output/mfa_space_patch_latent_distances_240-64x64x128-approx.npz
