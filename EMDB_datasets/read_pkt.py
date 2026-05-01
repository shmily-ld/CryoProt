import pickle

with open("EMD-13830_7q5a.pkt", "rb") as f:
    data = pickle.load(f)

print(data.keys())

print("sequence length:", len(data["sequence"]))
print("ca_coords:", data["ca_coords"].shape)
print("esm_embedding:", data["esm_embedding"].shape)
print("map_boxes:", data["map_boxes"].shape)

