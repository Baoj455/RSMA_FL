from torchvision import datasets, transforms
from utils.sampling import mnist_iid, mnist_mix, cifar_iid, cifar_mix
from models.Nets import MLP

def Model_Dataset(args, edge_server_coverage):
    if args.dataset == 'mnist':
        trans_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        dataset_train = datasets.MNIST('../data/mnist/', train=True, download=True, transform=trans_mnist)
        dataset_test = datasets.MNIST('../data/mnist/', train=False, download=True, transform=trans_mnist)
        # sample users
        if args.iid:
            dict_users = mnist_iid(dataset_train, args.num_users)
        else:
            dict_users = mnist_mix(dataset_train, args.num_users, args.num_cells, edge_server_coverage)
    elif args.dataset == 'cifar':
        trans_cifar = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        dataset_train = datasets.CIFAR10('../data/cifar', train=True, download=True, transform=trans_cifar)
        dataset_test = datasets.CIFAR10('../data/cifar', train=False, download=True, transform=trans_cifar)
        if args.iid:
            dict_users = cifar_iid(dataset_train, args.num_users)
        else:
            dict_users = cifar_mix(dataset_train, args.num_users, args.num_cells, edge_server_coverage)
    else:
        exit('Error: unrecognized dataset')
    # build model
    if args.model == 'mlp' and args.dataset == 'mnist':
        net_glob_fed = MLP(dim_in=784, dim_out=10).to(args.device)
    elif args.model == 'mlp' and args.dataset == 'cifar':
        net_glob_fed = MLP(dim_in=3072, dim_out=10).to(args.device)
    else:
        exit('Error: unrecognized model')
    return net_glob_fed, dict_users, dataset_train, dataset_test
