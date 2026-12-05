# here put the import lib
from generators.generator import Generator
from generators.data import BertRecTrainDataset
from torch.utils.data import DataLoader, RandomSampler
from utils.utils import unzip_data, unzip_data_with_user



class BertGenerator(Generator):

    def __init__(self, args, logger, device):

        super().__init__(args, logger, device)
    

    def make_trainloader(self):
        
        if getattr(self.args, "use_user_persona", False):
            train_dataset, users = unzip_data_with_user(self.train, aug=self.args.aug)
        else:
            train_dataset = unzip_data(self.train, aug=self.args.aug)
            users = None
        self.train_dataset = BertRecTrainDataset(self.args, train_dataset, self.item_num, self.args.max_len, users=users)

        train_dataloader = DataLoader(self.train_dataset,
                                      sampler=RandomSampler(self.train_dataset),
                                      batch_size=self.bs,
                                      num_workers=self.num_workers)
    
        return train_dataloader


