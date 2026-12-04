from datasets import Dataset, load_dataset

print("Streaming 2,500 BigEarthNet paired tiles...")
ds_ben = load_dataset("GFM-Bench/BigEarthNet", split="train", streaming=True, trust_remote_code=True)
ben_subset = list(ds_ben.take(2500))
Dataset.from_list(ben_subset).save_to_disk("datasets/bigearthnet_subset")
print("Saved BigEarthNet subset!")

print("Streaming 250 VRSBench samples...")
ds_vrs = load_dataset("xiang709/VRSBench", split="validation", streaming=True)
vrs_subset = list(ds_vrs.take(250))
Dataset.from_list(vrs_subset).save_to_disk("datasets/vrsbench")
print("Saved VRSBench subset!")