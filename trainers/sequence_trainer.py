# here put the import lib
import os
import time
import pickle
import csv
import json
import torch
import numpy as np
from tqdm import tqdm
from trainers.trainer import Trainer
from models.SASRec import SASRec_seq
from models.Bert4Rec import Bert4Rec
from models.GRU4Rec import GRU4Rec
from models.BPBC import BPBCSASRec, BPBCBert4Rec, BPBCGRU4Rec
from utils.utils import metric_report, metric_len_report, record_csv, metric_pop_report
from utils.utils import metric_len_5group, metric_pop_5group


class SeqTrainer(Trainer):

    def __init__(self, args, logger, writer, device, generator):

        super().__init__(args, logger, writer, device, generator)


    def _create_model(self):
        '''create your model'''
        if self.args.model_name == 'sasrec_seq':
            self.model = SASRec_seq(self.user_num, self.item_num, self.device, self.args)
        elif self.args.model_name == 'bert4rec':
            self.model = Bert4Rec(self.user_num, self.item_num, self.device, self.args)
        elif self.args.model_name == 'gru4rec':
            self.model = GRU4Rec(self.user_num, self.item_num, self.device, self.args)
        
        elif self.args.model_name == "bpbc_sasrec":
            self.model = BPBCSASRec(self.user_num, self.item_num, self.device, self.args)
        elif self.args.model_name == "bpbc_bert4rec":
            self.model = BPBCBert4Rec(self.user_num, self.item_num, self.device, self.args)
        elif self.args.model_name == "bpbc_gru4rec":
            self.model = BPBCGRU4Rec(self.user_num, self.item_num, self.device, self.args)
        
        else:
            raise ValueError
        
        self.model.to(self.device)
    

    def _train_one_epoch(self, epoch):

        tr_loss = 0
        nb_tr_examples, nb_tr_steps = 0, 0
        train_time = []

        self.model.train()
        prog_iter = tqdm(self.train_loader, leave=False, desc='Training')

        for step, batch in enumerate(prog_iter):
            if self.args.debug_max_train_batches and step >= self.args.debug_max_train_batches:
                break

            batch = tuple(t.to(self.device) for t in batch)

            train_start = time.time()
            inputs = self._prepare_train_inputs(batch)
            loss = self.model(**inputs)
            loss.backward()

            tr_loss += loss.item()
            nb_tr_examples += 1
            nb_tr_steps += 1

            # Display loss
            prog_iter.set_postfix(loss='%.4f' % (tr_loss / nb_tr_steps))

            self.optimizer.step()
            self.optimizer.zero_grad()

            train_end = time.time()
            train_time.append(train_end-train_start)

        self.writer.add_scalar('train/loss', tr_loss / nb_tr_steps, epoch)

    def _load_eval_checkpoint(self):
        model_state_dict = torch.load(os.path.join(self.args.output_dir, 'pytorch_model.bin'))
        state_dict = model_state_dict['state_dict'] if isinstance(model_state_dict, dict) and 'state_dict' in model_state_dict else model_state_dict
        try:
            self.model.load_state_dict(state_dict)
        except RuntimeError as exc:
            self.logger.info("Strict checkpoint load failed; retrying with strict=False for backward-compatible diagnostics.")
            self.logger.info(str(exc))
            missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
            if missing:
                self.logger.info("Missing checkpoint keys initialized from current defaults: %s", list(missing))
            if unexpected:
                self.logger.info("Unexpected checkpoint keys ignored: %s", list(unexpected))
        self.model.to(self.device)



    def eval(self, epoch=0, test=False):

        print('')
        if test:
            self.logger.info("\n----------------------------------------------------------------")
            if getattr(self.args, "eval_on_valid", False):
                self.logger.info("********** Running best-checkpoint validation **********")
                desc = 'ValidatingBest'
            else:
                self.logger.info("********** Running test **********")
                desc = 'Testing'
            self._load_eval_checkpoint()
            test_loader = self.valid_loader if getattr(self.args, "eval_on_valid", False) else self.test_loader
        
        else:
            self.logger.info("\n----------------------------------")
            self.logger.info("********** Epoch: %d eval **********" % epoch)
            desc = 'Evaluating'
            test_loader = self.valid_loader
        
        self.model.eval()
        pred_rank = torch.empty(0).to(self.device)
        seq_len = torch.empty(0).to(self.device)
        target_items = torch.empty(0).to(self.device)
        detail_rows = []
        dump_details = bool(getattr(self.args, "dump_eval_details", "")) and test
        detail_offset = 0

        for step, batch in enumerate(tqdm(test_loader, desc=desc)):
            if self.args.debug_max_eval_batches and step >= self.args.debug_max_eval_batches:
                break

            batch = tuple(t.to(self.device) for t in batch)
            inputs = self._prepare_eval_inputs(batch)
            seq_len = torch.cat([seq_len, torch.sum(inputs["seq"]>0, dim=1)])
            target_items = torch.cat([target_items, inputs["pos"]])
            
            with torch.no_grad():

                inputs["item_indices"] = torch.cat([inputs["pos"].unsqueeze(1), inputs["neg"]], dim=1)
                pred_logits = -self.model.predict(**inputs)
                model_scores = -pred_logits

                per_pred_rank = torch.argsort(torch.argsort(pred_logits))[:, 0]
                pred_rank = torch.cat([pred_rank, per_pred_rank])

                if dump_details:
                    candidates = inputs["item_indices"]
                    neg_scores = model_scores[:, 1:]
                    max_neg_scores, max_neg_pos = torch.max(neg_scores, dim=1)
                    topk = min(10, candidates.shape[1])
                    top_scores, top_pos = torch.topk(model_scores, k=topk, dim=1)
                    top_items = torch.gather(candidates, 1, top_pos)

                    batch_seq_len = torch.sum(inputs["seq"] > 0, dim=1).detach().cpu().numpy()
                    batch_rank = per_pred_rank.detach().cpu().numpy()
                    batch_target = inputs["pos"].detach().cpu().numpy()
                    batch_pos_score = model_scores[:, 0].detach().cpu().numpy()
                    batch_max_neg_score = max_neg_scores.detach().cpu().numpy()
                    batch_max_neg_item = torch.gather(inputs["neg"], 1, max_neg_pos.unsqueeze(1)).squeeze(1).detach().cpu().numpy()
                    batch_top_items = top_items.detach().cpu().numpy()
                    batch_top_scores = top_scores.detach().cpu().numpy()
                    user_ids = inputs.get("user_id")
                    if user_ids is not None:
                        user_ids = user_ids.detach().cpu().numpy()

                    for row_idx in range(candidates.shape[0]):
                        target_item = int(batch_target[row_idx])
                        target_pop = float(self.item_pop[target_item]) if target_item < len(self.item_pop) else 0.0
                        rank = int(batch_rank[row_idx])
                        detail_rows.append({
                            "row": detail_offset + row_idx,
                            "user_id": int(user_ids[row_idx]) if user_ids is not None else "",
                            "seq_len": int(batch_seq_len[row_idx]),
                            "target_item": target_item,
                            "target_pop": target_pop,
                            "rank": rank,
                            "hit10": int(rank < 10),
                            "ndcg10": float(1.0 / np.log2(rank + 2)) if rank < 10 else 0.0,
                            "pos_score": float(batch_pos_score[row_idx]),
                            "best_neg_item": int(batch_max_neg_item[row_idx]),
                            "best_neg_score": float(batch_max_neg_score[row_idx]),
                            "margin_to_best_neg": float(batch_pos_score[row_idx] - batch_max_neg_score[row_idx]),
                            "top10_items": json.dumps([int(x) for x in batch_top_items[row_idx].tolist()]),
                            "top10_scores": json.dumps([float(x) for x in batch_top_scores[row_idx].tolist()]),
                        })
                    detail_offset += candidates.shape[0]

        self.logger.info('')
        res_dict = metric_report(pred_rank.detach().cpu().numpy())
        res_len_dict = metric_len_report(pred_rank.detach().cpu().numpy(), seq_len.detach().cpu().numpy(), aug_len=self.args.aug_seq_len, args=self.args)
        res_pop_dict = metric_pop_report(pred_rank.detach().cpu().numpy(), self.item_pop, target_items.detach().cpu().numpy(), args=self.args)

        self.logger.info("Overall Performance:")
        for k, v in res_dict.items():
            if not test:
                self.writer.add_scalar('Test/{}'.format(k), v, epoch)
            self.logger.info('\t %s: %.5f' % (k, v))

        if test:
            self.logger.info("User Group Performance:")
            for k, v in res_len_dict.items():
                if not test:
                    self.writer.add_scalar('Test/{}'.format(k), v, epoch)
                self.logger.info('\t %s: %.5f' % (k, v))
            self.logger.info("Item Group Performance:")
            for k, v in res_pop_dict.items():
                if not test:
                    self.writer.add_scalar('Test/{}'.format(k), v, epoch)
                self.logger.info('\t %s: %.5f' % (k, v))
        
        res_dict = {**res_dict, **res_len_dict, **res_pop_dict}

        if test:
            record_csv(self.args, res_dict)
            if dump_details:
                self._dump_eval_details(detail_rows)
        
        return res_dict

    def _dump_eval_details(self, rows):
        if not rows:
            return
        dump_path = self.args.dump_eval_details
        dump_dir = os.path.dirname(dump_path)
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)
        fieldnames = list(rows[0].keys())
        with open(dump_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        self.logger.info("Dumped per-sample eval diagnostics to %s", dump_path)
    


    def save_user_emb(self):

        model_state_dict = torch.load(os.path.join(self.args.output_dir, 'pytorch_model.bin'))
        try:
            self.model.load_state_dict(model_state_dict['state_dict'])
        except:
            self.model.load_state_dict(model_state_dict)
        self.model.to(self.device)
        test_loader = self.test_loader

        self.model.eval()
        user_emb = torch.empty(0).to(self.device)
        desc = 'Running'

        for batch in tqdm(test_loader, desc=desc):

            batch = tuple(t.to(self.device) for t in batch)
            inputs = self._prepare_eval_inputs(batch)
            
            with torch.no_grad():

                per_user_emb = self.model.get_user_emb(**inputs)
                user_emb = torch.cat([user_emb, per_user_emb], dim=0)
        
        user_emb = user_emb.detach().cpu().numpy()
        save_dir = os.path.join("./data", self.args.dataset, "handled")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, "usr_emb_{}.pkl".format(self.args.model_name))
        pickle.dump(user_emb, open(save_path, "wb"))

    

    def save_item_emb(self):

        model_state_dict = torch.load(os.path.join(self.args.output_dir, 'pytorch_model.bin'))
        try:
            self.model.load_state_dict(model_state_dict['state_dict'])
        except:
            self.model.load_state_dict(model_state_dict)
        self.model.to(self.device)

        all_index = torch.arange(start=1, end=self.item_num+1).to(self.device)
        item_emb = self.model._get_embedding(all_index)
        item_emb = item_emb.detach().cpu().numpy()
        save_dir = os.path.join("./data", self.args.dataset, "handled")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, "itm_emb_{}.pkl".format(self.args.model_name))
        pickle.dump(item_emb, open(save_path, "wb"))


    
    def test_group(self):

        print('')
        self.logger.info("\n----------------------------------------------------------------")
        self.logger.info("********** Running Group test **********")
        desc = 'Testing'
        model_state_dict = torch.load(os.path.join(self.args.output_dir, 'pytorch_model.bin'))
        self.model.load_state_dict(model_state_dict['state_dict'])
        self.model.to(self.device)
        test_loader = self.test_loader
        
        self.model.eval()
        pred_rank = torch.empty(0).to(self.device)
        seq_len = torch.empty(0).to(self.device)
        target_items = torch.empty(0).to(self.device)

        for batch in tqdm(test_loader, desc=desc):

            batch = tuple(t.to(self.device) for t in batch)
            inputs = self._prepare_eval_inputs(batch)
            seq_len = torch.cat([seq_len, torch.sum(inputs["seq"]>0, dim=1)])
            target_items = torch.cat([target_items, inputs["pos"]])
            
            with torch.no_grad():

                inputs["item_indices"] = torch.cat([inputs["pos"].unsqueeze(1), inputs["neg"]], dim=1)
                pred_logits = -self.model.predict(**inputs)

                per_pred_rank = torch.argsort(torch.argsort(pred_logits))[:, 0]
                pred_rank = torch.cat([pred_rank, per_pred_rank])

        self.logger.info('')
        res_dict = metric_report(pred_rank.detach().cpu().numpy())
        # res_len_dict = metric_len_report(pred_rank.detach().cpu().numpy(), seq_len.detach().cpu().numpy(), aug_len=self.args.aug_seq_len, args=self.args)
        # res_pop_dict = metric_pop_report(pred_rank.detach().cpu().numpy(), self.item_pop, target_items.detach().cpu().numpy(), args=self.args)
        hr_len, ndcg_len, count_len = metric_len_5group(pred_rank.detach().cpu().numpy(), seq_len.detach().cpu().numpy(), [5, 10, 15, 20])
        hr_pop, ndcg_pop, count_pop = metric_pop_5group(pred_rank.detach().cpu().numpy(), self.item_pop,  target_items.detach().cpu().numpy(), [5, 10, 20, 40])

        self.logger.info("Overall Performance:")
        for k, v in res_dict.items():
            self.logger.info('\t %s: %.5f' % (k, v))

        self.logger.info("User Group Performance:")
        for i, (hr, ndcg) in enumerate(zip(hr_len, ndcg_len)):
            self.logger.info('The %d Group: HR %.4f, NDCG %.4f' % (i, hr, ndcg))
        self.logger.info("Item Group Performance:")
        for i, (hr, ndcg) in enumerate(zip(hr_pop, ndcg_pop)):
            self.logger.info('The %d Group: HR %.4f, NDCG %.4f' % (i, hr, ndcg))
        
        
        return res_dict
    
