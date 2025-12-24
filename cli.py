from train import main

print("Foundation SSL Trainer")

dataset_dir = input("Dataset directory: ").strip()
num_gpus = int(input("Number of GPUs: ").strip())
batch_size = int(input("Batch size per GPU: ").strip())
epochs = int(input("Epochs: ").strip())
out_dim = int(input("Feature dimension: ").strip())

class Args:
    pass

args = Args()
args.dataset_dir = dataset_dir
args.gpus = num_gpus
args.batch_size = batch_size
args.epochs = epochs
args.out_dim = out_dim

main(args)
