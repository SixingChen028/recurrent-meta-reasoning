import os
import json
import argparse


class ArgParser:
    """
    An ArgumentParser.
    """

    def __init__(self):
        """
        Initialize the parser.
        """

        # initialize parser
        self.parser = argparse.ArgumentParser()

        # parse arguments
        self.parse_args()
    

    def parse_args(self):
        """
        Parse arguments with default values.

        Note: be careful when editing basic parameters.
        """

        # job parameters
        self.parser.add_argument('--jobid', type = str, default = '0', help = 'job id')
        self.parser.add_argument('--path', type = str, default = os.path.join(os.getcwd(), 'results'), help = 'path to store results')

        # network parameters
        self.parser.add_argument('--hidden_size', type = int, default = 64, help = 'hidden size')

        # environment parameters
        self.parser.add_argument('--reward_point', type = float, default = 2., help = 'reward point')
        self.parser.add_argument('--default_point', type = float, default = -1., help = 'default point')
        self.parser.add_argument('--t_max', type = int, default = 15, help = 'max time steps per episode')
        self.parser.add_argument('--cost', type = float, default = 0.02, help = 'cost per action')
        self.parser.add_argument('--cost_pretrain', type = float, default = 0.01, help = 'cost per action in pretraining')
        self.parser.add_argument('--on_path_bonus', type = float, default = 0.05, help = 'on-path bonus in pretraining')
        self.parser.add_argument('--bonus_mode', type = str, default = 'unordered', help = 'on-path bonus mode (unordered or ordered)')
        self.parser.add_argument('--scale_factor', type = float, default = 1 / 2, help = 'reward scale factor')
        self.parser.add_argument('--shuffle_nodes', type = bool, default = True, help = 'if shuffle nodes every episode')
        self.parser.add_argument('--sr_corrupt', type = int, default = 0, help = 'if corrupt successor features')
        self.parser.add_argument('--sr_corrupt_mode', type = str, default = 'episode', help = 'successor feature corruption mode (world, rule, or episode)')
        self.parser.add_argument('--sr_corrupt_mode_pretrain', type = str, default = 'world', help = 'successor feature corruption mode in pretraining')

        # training parameters
        self.parser.add_argument('--num_episodes', type = int, default = 20000000, help = 'training episodes')
        self.parser.add_argument('--num_episodes_pretrain', type = int, default = 20000000, help = 'training episodes in pretraining')
        self.parser.add_argument('--lr', type = float, default = 1e-3, help = 'learning rate')
        self.parser.add_argument('--batch_size', type = int, default = 40, help = 'batch_size')
        self.parser.add_argument('--max_grad_norm', type = float, default = 1.0, help = 'gradient clipping')
        self.parser.add_argument('--gamma', type = float, default = 1.0, help = 'temporal discount')
        self.parser.add_argument('--lamda', type = float, default = 1.0, help = 'generalized advantage estimation coefficient')
        self.parser.add_argument('--beta_v', type = float, default = 0.05, help = 'value loss coefficient')
        self.parser.add_argument('--beta_e', type = float, default = 0.05, help = 'entropy regularization coefficient')
        self.parser.add_argument('--beta_e_init', type = float, default = 0.05, help = 'initial entropy regularization coefficient')
        self.parser.add_argument('--beta_e_final', type = float, default = 0.01, help = 'final entropy regularization coefficient')
        self.parser.add_argument('--kappa_squared', type = float, default = 0., help = 'noise proportion in hidden state variance')

        # parse arguments
        self.args = self.parser.parse_args()
    

    def write_args(self, args_dict):
        """
        Edit arguments.
        """

        for key, value in args_dict.items():
            if hasattr(self.args, key):
                setattr(self.args, key, value)
            else:
                print(f'Warning: {key} is not a valid argument. It will be ignored.')
        
    
    def save_args(self, path):
        """
        Save arguments.
        """

        with open(path, 'w') as f:
            json.dump(vars(self.args), f, indent = 4)

    
    def load_args(self, path):
        """
        Load arguments.
        """

        # error detection
        if not os.path.exists(path):
            raise FileNotFoundError(f'File not found: {path}')
        
        # load json
        with open(path, 'r') as f:
            args_dict = json.load(f)

        # write args
        self.write_args(args_dict)

        return self.args



class Args:
    """
    An argument class.
    """
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)




if __name__ == '__main__':
    # testing
    parser = ArgParser()
    print(parser.args)

    # parser.save_args(os.path.join(os.getcwd(), 'args.p'))

    # parser.load_args(os.path.join(os.getcwd(), 'args.p'))
    # print(parser.args)
