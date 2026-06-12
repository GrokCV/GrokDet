import torch
import numpy as np
from mmengine.evaluator import BaseMetric

class GridScreeningMetric(BaseMetric):
    """Grid screening binary metric."""
    
    def __init__(self, cls_threshold=0.4, gt_pos_threshold=0.5, **kwargs):
        super().__init__(**kwargs)
        self.cls_threshold = cls_threshold 
        self.gt_pos_threshold = gt_pos_threshold

    def process(self, data_batch, data_samples):
        for data_sample in data_samples:
            # ---------------------------------------------------------
            # [Fix] 兼容 data_sample 是 dict 或 DetDataSample 对象的情况
            # ---------------------------------------------------------
            pred_instances = None
            pred_cls = None
            gt_cls_map = None

            # 1. 先尝试从 data_sample 读取 Stage1 预测热图
            if isinstance(data_sample, dict):
                pred_instances = data_sample.get('pred_instances', None)
                pred_cls = data_sample.get('pred_cls_map', None)
            else:
                pred_instances = getattr(data_sample, 'pred_instances', None)
                pred_cls = getattr(data_sample, 'pred_cls_map', None)

            # 2. 从 pred_instances 中获取 cls_heatmap 和 gt_cls_map
            # pred_instances 也可能是 dict 或 InstanceData 对象
            if pred_instances is not None:
                if isinstance(pred_instances, dict):
                    if pred_cls is None:
                        pred_cls = pred_instances.get('cls_heatmap', None)
                    # 优先从 pred_instances 找 gt (这是筛选 head 中放入的)
                    if 'gt_cls_map' in pred_instances:
                        gt_cls_map = pred_instances['gt_cls_map']
                else:
                    if pred_cls is None:
                        pred_cls = getattr(pred_instances, 'cls_heatmap', None)
                    if hasattr(pred_instances, 'gt_cls_map'):
                        gt_cls_map = pred_instances.gt_cls_map

            # 3. 兼容从 metainfo 读取 Stage1 预测热图
            if pred_cls is None:
                if isinstance(data_sample, dict):
                    if 'metainfo' in data_sample:
                        pred_cls = data_sample['metainfo'].get('pred_cls_map', None)
                else:
                    if hasattr(data_sample, 'metainfo'):
                        pred_cls = data_sample.metainfo.get('pred_cls_map', None)
            
            # 4. 如果 gt_cls_map 还没找到，去 data_sample 其他地方找 (兼容旧逻辑)
            if gt_cls_map is None:
                if isinstance(data_sample, dict):
                    gt_cls_map = data_sample.get('gt_cls_map', None)
                    if gt_cls_map is None and 'metainfo' in data_sample:
                        gt_cls_map = data_sample['metainfo'].get('gt_cls_map', None)
                else:
                    if hasattr(data_sample, 'gt_cls_map'):
                         gt_cls_map = data_sample.gt_cls_map
                    elif hasattr(data_sample, 'metainfo') and 'gt_cls_map' in data_sample.metainfo:
                         gt_cls_map = data_sample.metainfo['gt_cls_map']

            if pred_cls is None or gt_cls_map is None:
                # 如果数据缺失，跳过当前样本
                continue
            
            # 确保是 Tensor (如果被转成了 list 或 numpy)
            if not isinstance(gt_cls_map, torch.Tensor):
                gt_cls_map = torch.tensor(gt_cls_map)
            if not isinstance(pred_cls, torch.Tensor):
                pred_cls = torch.tensor(pred_cls)
            
            self.results.append({
                'pred_cls': pred_cls.squeeze().cpu().numpy(),
                'gt_cls': gt_cls_map.squeeze().cpu().numpy(),
            })

    def compute_metrics(self, results: list) -> dict:
        metrics = {}
        log_msg = "\n" + "="*50 + "\n"
        
        # ==========================================
        # 二分类详细评估 (Stride 32)
        # ==========================================
        all_pred_cls = []
        all_gt_cls = []
        for res in results:
            all_pred_cls.append(res['pred_cls'].flatten())
            all_gt_cls.append(res['gt_cls'].flatten())
            
        if all_pred_cls:
            p_cls_flat = np.concatenate(all_pred_cls)
            g_cls_flat = np.concatenate(all_gt_cls)

            valid_mask = g_cls_flat >= 0
            num_ignored = int((~valid_mask).sum())
            p_cls_flat = p_cls_flat[valid_mask]
            g_cls_flat = g_cls_flat[valid_mask]

            # 兼容区域标签：先把 GT 二值化再算二分类指标
            g_cls_bin = (g_cls_flat >= self.gt_pos_threshold).astype(int)
            p_cls_bin = (p_cls_flat > self.cls_threshold).astype(int)
            
            tp = int(np.logical_and(g_cls_bin == 1, p_cls_bin == 1).sum())
            fp = int(np.logical_and(g_cls_bin == 0, p_cls_bin == 1).sum())
            fn = int(np.logical_and(g_cls_bin == 1, p_cls_bin == 0).sum())
            tn = int(np.logical_and(g_cls_bin == 0, p_cls_bin == 0).sum())
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            metrics['binary_Recall'] = r
            metrics['binary_Precision'] = p
            metrics['binary_F1'] = f1
            metrics['binary_Ignore'] = num_ignored
            
            log_msg += f"二分类评估 (Threshold={self.cls_threshold})\n"
            log_msg += "-"*50 + "\n"
            log_msg += f"TP (检出)  : {tp}\n"
            log_msg += f"FP (误报)  : {fp}\n"
            log_msg += f"FN (漏检)  : {fn}\n"
            log_msg += f"TN (正确负): {tn}\n"
            log_msg += f"Ignore    : {num_ignored}\n"
            log_msg += f"Metrics    : Recall={r:.2%} | Prec={p:.2%} | F1={f1:.2%}\n"
            log_msg += "="*50 + "\n"
            
        print(log_msg)
        return metrics
