import copy
import os
import pandas as pd
import numpy as np
from datetime import datetime

# 项目根目录（兼容从任意目录运行）
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.light_autoencoder import LightAutoencoder
from models.resnet import resnet18
from utils.watermark_reconstruction import WatermarkReconstructor
from utils.delta_pcc_utils import evaluate_delta_pcc, calculate_fixed_tau, format_delta_pcc_result, print_delta_pcc_summary
from utils.watermark_sim_utils import (
    compute_watermark_similarity,
    format_watermark_similarity,
    print_watermark_similarity,
)

def load_test_data(dataset_name: str, batch_size: int = 128, data_dir: str = './data'):
    """
    根据数据集名称加载相应的测试数据
    
    Args:
        dataset_name: 数据集名称 ('cifar10', 'cifar100', 'chestmnist', 'mnist')
        batch_size: 批次大小
        data_dir: 数据目录
        
    Returns:
        测试数据加载器
    """
    if dataset_name.lower() == 'cifar10':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
        ])
        test_dataset = datasets.CIFAR10(data_dir, train=False, download=True, transform=transform)
        
    elif dataset_name.lower() == 'cifar100':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        test_dataset = datasets.CIFAR100(data_dir, train=False, download=True, transform=transform)
        
    elif dataset_name.lower() == 'chestmnist':
        normalize = transforms.Normalize(mean=[0.5], std=[0.5])
        transform = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])

        from utils.dataset import LocalChestMNISTDataset
        dataset_path = os.path.join(data_dir, 'chestmnist.npz')
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"ChestMNIST数据集文件不存在: {dataset_path}")
        
        test_dataset = LocalChestMNISTDataset(dataset_path, split='test', transform=transform)
        
    elif dataset_name.lower() == 'mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        test_dataset = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
        
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")
    
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    print(f"✓ 已加载{dataset_name.upper()}测试集: {len(test_dataset)} 个样本")
    return test_loader

def load_mnist_test_data(batch_size: int = 128, data_dir: str = './data'):
    """
    加载MNIST测试数据，使用与训练时相同的数据预处理策略
    
    Args:
        batch_size: 批次大小
        data_dir: 数据目录
        
    Returns:
        MNIST测试数据加载器
    """
    return load_test_data('mnist', batch_size, data_dir)

def build_autoencoder_from_watermark(watermark_params, decoder_path: str, device: str = 'cuda'):
    """
    从水印参数构建自编码器
    
    Args:
        watermark_params: 从主模型中提取的水印参数
        decoder_path: 解码器权重文件路径
        device: 设备类型
        
    Returns:
        构建的自编码器模型
    """
    try:
        # 创建自编码器实例
        autoencoder = LightAutoencoder().to(device)
        
        # 从水印参数构建编码器
        # 这里需要根据实际的水印参数结构来映射到编码器层
        # 假设watermark_params是一个字典，包含编码器各层的参数
        if isinstance(watermark_params, dict):
            encoder_state_dict = {}
            for name, param in watermark_params.items():
                if 'encoder' in name:
                    encoder_state_dict[name] = param
            autoencoder.encoder.load_state_dict(encoder_state_dict)
        else:
            # 如果watermark_params是张量，需要重新整形并分配到编码器层
            print("⚠️  水印参数格式需要进一步处理")
            return None
        
        # 加载预训练的解码器
        if os.path.exists(decoder_path):
            decoder_state_dict = torch.load(decoder_path, map_location=device, weights_only=False)
            autoencoder.decoder.load_state_dict(decoder_state_dict)
            print(f"✓ 已加载解码器: {decoder_path}")
        else:
            print(f"❌ 解码器文件不存在: {decoder_path}")
            return None
        
        autoencoder.eval()
        return autoencoder
        
    except Exception as e:
        print(f"❌ 构建自编码器失败: {e}")
        return None



def load_main_task_model(model_path: str, device: str = 'cuda'):
    """
    加载主任务模型，自动从checkpoint推断数据集参数
    
    Args:
        model_path: 模型文件路径
        device: 设备类型
        
    Returns:
        tuple: (加载的模型, 模型信息字典)
    """
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        return None, None
    
    # 加载checkpoint获取参数信息
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # 从checkpoint中获取数据集参数
    net_info = checkpoint.get('net_info', {})
    arguments = checkpoint.get('arguments', {})
    
    # 优先从arguments获取，否则使用默认值
    dataset = arguments.get('dataset', 'chestmnist')
    model_name = arguments.get('model_name', 'unknown')
    
    # 如果无法从arguments获取model_name，尝试从路径提取
    if model_name == 'unknown':
        # 从模型路径提取模型名称
        normalized_path = model_path.replace('\\', '/')
        path_parts = normalized_path.split('/')
        for part in path_parts:
            if part in ['resnet', 'alexnet']:
                model_name = part
                break
        else:
            model_name = 'resnet'  # 默认使用resnet
    
    # 数据集预设配置（与 utils/args.py 保持一致）
    DATASET_PRESETS = {
        'chestmnist': {
            'num_classes': 14,
            'in_channels': 1,
            'input_size': 28,
        },
        'cifar10': {
            'num_classes': 10,
            'in_channels': 3,
            'input_size': 32,
        },
        'cifar100': {
            'num_classes': 100,
            'in_channels': 3,
            'input_size': 32,
        },
        'imagenet': {
            'num_classes': 1000,
            'in_channels': 3,
            'input_size': 224,
        },
    }
    
    # 根据数据集获取预设值
    ds_key = dataset.lower()
    preset = DATASET_PRESETS.get(ds_key, DATASET_PRESETS['chestmnist'])  # 默认使用chestmnist预设
    
    # 优先从arguments获取，如果为None则使用预设值
    num_classes = arguments.get('num_classes')
    if num_classes is None:
        num_classes = preset['num_classes']
    
    in_channels = arguments.get('in_channels')
    if in_channels is None:
        in_channels = preset['in_channels']
    
    input_size = arguments.get('input_size')
    if input_size is None:
        input_size = preset['input_size']
    
    # 构建模型信息字典
    model_info = {
        'dataset': dataset,
        'num_classes': num_classes,
        'in_channels': in_channels,
        'input_size': input_size,
        'model_name': model_name,
        'model_path': model_path,
        'model_filename': os.path.basename(model_path)
    }
    
    print(f"✓ 检测到数据集: {dataset}, 类别数: {num_classes}, 输入通道: {in_channels}, 输入尺寸: {input_size}")
    print(f"✓ 模型类型: {model_name}")
    
    # 根据模型名称创建对应的模型实例
    if model_name in ['alexnet']:
        from models.alexnet import alexnet
        model = alexnet(num_classes=num_classes, in_channels=in_channels, input_size=input_size)
    elif model_name in ['resnet', 'resnet18']:
        model = resnet18(num_classes=num_classes, in_channels=in_channels, input_size=input_size)
    else:
        print(f"⚠️  未知模型类型: {model_name}，使用默认resnet18")
        model = resnet18(num_classes=num_classes, in_channels=in_channels, input_size=input_size)

    # 加载模型权重
    model.load_state_dict(checkpoint['net_info']['best_model'][0])
    print(f"✓ 已加载主任务模型: {model_path}")
    
    model = model.to(device)
    model.eval()
    
    return model, model_info

def evaluate_model_accuracy(model, test_loader, device='cuda', dataset_type='chestmnist'):
    """
    评估模型在测试集上的准确率
    
    Args:
        model: 待评估的模型
        test_loader: 测试数据加载器
        device: 设备类型
        dataset_type: 数据集类型，用于确定评估方式
        
    Returns:
        float: 模型准确率
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            
            if dataset_type.lower() == 'chestmnist':
                # 多标签分类：使用sigmoid + 阈值0.5
                predicted = (torch.sigmoid(outputs) > 0.5).float()
                # 计算样本级准确率（所有标签都正确才算正确）
                correct += (predicted == target).all(dim=1).sum().item()
            else:
                # 单标签分类：使用argmax
                _, predicted = torch.max(outputs.data, 1)
                correct += (predicted == target).sum().item()
            
            total += target.size(0)
    
    accuracy = correct / total
    return accuracy

def evaluate_model_auc(model, test_loader, device='cuda', dataset_type='chestmnist'):
    """
    评估模型在测试集上的AUC
    
    Args:
        model: 待评估的模型
        test_loader: 测试数据加载器
        device: 设备类型
        dataset_type: 数据集类型，用于确定评估方式
        
    Returns:
        float: 模型AUC（多标签任务取平均AUC）
    """
    import numpy as np
    from sklearn.metrics import roc_auc_score
    
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            
            if dataset_type.lower() == 'chestmnist':
                # 多标签分类：使用sigmoid输出概率
                predictions = torch.sigmoid(outputs).cpu().numpy()
                targets = target.cpu().numpy()
            else:
                # 单标签分类：使用softmax输出概率
                predictions = torch.softmax(outputs, dim=1).cpu().numpy()
                targets = target.cpu().numpy()
            
            all_predictions.append(predictions)
            all_targets.append(targets)
    
    # 合并所有批次的结果
    all_predictions = np.vstack(all_predictions)
    all_targets = np.vstack(all_targets) if dataset_type.lower() == 'chestmnist' else np.hstack(all_targets)
    
    if dataset_type.lower() == 'chestmnist':
        # 多标签分类：计算每个标签的AUC然后取平均
        auc_scores = []
        for i in range(all_targets.shape[1]):
            try:
                auc = roc_auc_score(all_targets[:, i], all_predictions[:, i])
                auc_scores.append(auc)
            except ValueError:
                # 如果某个标签只有一种类别，跳过
                continue
        
        if auc_scores:
            avg_auc = np.mean(auc_scores)
        else:
            avg_auc = 0.0
    else:
        # 单标签分类：计算多类AUC
        try:
            avg_auc = roc_auc_score(all_targets, all_predictions, multi_class='ovr', average='macro')
        except ValueError:
            avg_auc = 0.0
    
    return avg_auc

def threshold_pruning(model, pruning_ratio: float):
    """
    对模型进行阈值剪枝
    
    Args:
        model: 待剪枝的模型
        pruning_ratio: 剪枝比例 (0.0-1.0)
        
    Returns:
        剪枝后的模型
    """
    if pruning_ratio <= 0:
        return model
    
    # 创建模型副本
    pruned_model = copy.deepcopy(model)
    
    # 收集所有权重参数
    all_weights = []
    for name, param in pruned_model.named_parameters():
        if 'weight' in name:  # 只对权重进行剪枝，不包括偏置
            all_weights.append(param.data.view(-1))
    
    if not all_weights:
        print("警告: 没有找到可剪枝的权重参数")
        return pruned_model
    
    # 合并所有权重
    all_weights = torch.cat(all_weights)
    
    # 计算剪枝阈值
    total_params = len(all_weights)
    prune_count = int(total_params * pruning_ratio)
    keep_params = total_params - prune_count
    
    print(f"  剪枝配置: 总参数={total_params}, 保留={keep_params}, 剪枝={prune_count}")

    abs_weights = torch.abs(all_weights)
    # percentile 会返回第 rate% 位置的值作为阈值，例如 pruning_ratio=0.1 表示保留90%，percentile=10 表示10%处的值
    percentile = pruning_ratio * 100

    threshold_value = np.percentile(abs_weights.detach().cpu().numpy(), percentile)
    threshold = torch.tensor(threshold_value, dtype=abs_weights.dtype, device=abs_weights.device)
    
    print(f"  阈值计算: percentile={percentile:.2f}%, threshold={threshold:.9f}")
    
    # 应用剪枝
    pruned_count = 0
    total_count = 0
    
    for name, param in pruned_model.named_parameters():
        if 'weight' in name:
            mask = torch.abs(param.data) > threshold
            pruned_count += (~mask).sum().item()
            total_count += param.data.numel()

            param.data *= mask.float()
    
    print(f"剪枝完成: 阈值={threshold:.9f}, 剪枝={pruned_count}/{total_count} ({pruned_count/total_count:.1%}), 剩余={total_count-pruned_count} ({1-pruned_count/total_count:.1%})")
    
    return pruned_model

def evaluate_watermark_after_pruning(model, reconstructor, watermark_model=None):
    """
    评估剪枝后模型的水印完整性

    Args:
        model: 剪枝后的模型
        reconstructor: 水印重建器实例
        watermark_model: 用于水印提取的模型对象（推荐传递以确保参数顺序正确）

    Returns:
        水印重建结果
    """
    try:
        
        # 获取模型状态字典
        model_state_dict = model.state_dict()
        
        # 从所有客户端重建自编码器
        # 必须传递 watermark_model 对象以确保参数顺序与密钥矩阵生成时一致
        reconstructed_autoencoder = reconstructor.reconstruct_autoencoder_from_all_clients(model_state_dict, model=watermark_model)
        
        if reconstructed_autoencoder is None:
            print("❌ 水印重建失败")
            return None
        
        # 计算水印参数统计
        key_manager = reconstructor.key_manager
        all_client_ids = key_manager.list_clients()
        
        total_watermark_params = 0
        damaged_watermark_params = 0
        
        for client_id in all_client_ids:
            try:
                # 提取水印参数并检查剪枝影响
                # 必须传递 watermark_model 对象以确保参数顺序与密钥矩阵生成时一致
                watermark_values = key_manager.extract_watermark(model_state_dict, client_id, check_pruning=True, model=watermark_model)
                total_watermark_params += len(watermark_values)
                
                # 检查被剪枝的水印参数（完全等于0的参数）
                damaged_count = (watermark_values == 0.0).sum().item()
                damaged_watermark_params += damaged_count
                
            except Exception as e:
                pass  # 静默处理错误
        
        # 计算水印完整性指标
        if total_watermark_params > 0:
            watermark_integrity = 1.0 - (damaged_watermark_params / total_watermark_params)
        else:
            watermark_integrity = 0.0
        
        return {
            'reconstructed_autoencoder': reconstructed_autoencoder,
            'watermark_integrity': watermark_integrity,
            'total_watermark_params': total_watermark_params,
            'damaged_watermark_params': damaged_watermark_params
        }
        
    except Exception as e:
        print(f"❌ 水印评估失败: {e}")
        return None

def save_pruning_results(results, model_info, save_dir=None):
    """
    保存剪枝攻击实验结果
    
    Args:
        results: 实验结果列表
        model_info: 模型信息字典
        save_dir: 保存目录
    """
    if save_dir is None:
        save_dir = os.path.join(PROJECT_ROOT, 'save', 'pruning_results')
    os.makedirs(save_dir, exist_ok=True)
    
    # 生成时间戳
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 从模型信息中提取数据集和模型名称
    dataset = model_info.get('dataset', 'unknown')
    model_name = model_info.get('model_name', 'unknown')
    
    # 生成文件名
    filename_prefix = f'pruning_attack_{dataset}_{timestamp}'
    csv_file = os.path.join(save_dir, f'{filename_prefix}.csv')
    
    df_data = []
    for result in results:
        row = {
            'pruning_ratio': result['pruning_ratio'],
            'auc': result.get('auc_after', 0.0),
            'accuracy': result.get('accuracy_after', 0.0),
            'watermark_integrity': result['watermark_integrity'],
            'total_watermark_params': result['total_watermark_params'],
            'damaged_watermark_params': result['damaged_watermark_params'],
            'delta_pcc': result.get('delta_pcc', float('inf')),
            'wm_sim': result.get('wm_sim', None),
            'wm_sim_mean': result.get('wm_sim_mean', None),
            'wm_sim_min': result.get('wm_sim_min', None),
            'wm_rel_dev': result.get('wm_rel_dev', None),
            'wm_nonzero_ratio': result.get('wm_nonzero_ratio', None),
        }
        # 各客户端水印区域相似度（独立列）
        for key, value in result.items():
            if key.startswith('wm_sim_c'):
                row[key] = value
        row['is_infringement'] = result.get('is_infringement', False)
        row['result_text'] = result.get('result_text', '评估失败')
        df_data.append(row)
    
    df = pd.DataFrame(df_data)
    
    # 格式化数值列，保留6位小数
    numeric_columns = ['pruning_ratio', 'auc', 'accuracy', 'watermark_integrity', 
                      'total_watermark_params', 'damaged_watermark_params', 'delta_pcc',
                      'wm_sim', 'wm_sim_mean', 'wm_sim_min', 'wm_rel_dev', 'wm_nonzero_ratio']
    numeric_columns += [c for c in df.columns if c.startswith('wm_sim_c')]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: f"{x:.6f}" if pd.notna(x) and isinstance(x, (int, float)) else x)
    
    # 在CSV文件开头添加模型文件名信息
    model_filename = model_info.get('model_filename', 'unknown')
    
    # 先写入注释行，然后写入数据
    with open(csv_file, 'w', encoding='utf-8-sig') as f:
        f.write(f"# 模型文件: {model_filename}\n")
        f.write(f"# 数据集: {model_info.get('dataset', 'unknown')}\n")
        f.write(f"# 生成时间: {timestamp}\n")
        f.write("#\n")
    
    # 追加数据到文件
    df.to_csv(csv_file, mode='a', index=False, encoding='utf-8-sig')
    
    print(f"✓ 结果已保存到: {save_dir}")
    print(f"  - CSV文件: {csv_file}")

def main():
    """主函数"""
    import argparse
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='剪枝攻击实验')
    parser.add_argument('--model_path', type=str, 
                       default='./save/alexnet/cifar10/202511031151_Dp_0.1_iid_True_wm_enhanced_ep_150_le_2_cn_5_fra_1.0000_acc_0.9028_enhanced.pkl',
                       help='模型文件路径')
    parser.add_argument('--autoencoder_dir', type=str, 
                       default=os.path.join(PROJECT_ROOT, 'save', 'autoencoder'),
                       help='自编码器目录')
    parser.add_argument('--model_type', type=str, default='alexnet',
                       choices=['resnet', 'alexnet'],
                       help='模型类型')
    parser.add_argument('--client_num', type=int, default=5,
                       help='客户端数量')
    args = parser.parse_args()
    
    # 固定密钥矩阵路径（基于项目根目录，兼容从任意目录运行）
    KEY_MATRIX_BASE_DIR = os.path.join(PROJECT_ROOT, 'save', 'key_matrix')
    from utils.key_matrix_utils import get_key_matrix_path
    args.key_matrix_path = get_key_matrix_path(KEY_MATRIX_BASE_DIR, args.model_type, args.client_num)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 模型路径
    model_path = args.model_path
    
    # 密钥矩阵目录
    key_matrix_dir = args.key_matrix_path
    autoencoder_dir = args.autoencoder_dir
    
    # 加载主任务模型
    model, model_info = load_main_task_model(model_path, device)
    
    # 根据模型信息加载相应的测试数据
    dataset_name = model_info.get('dataset', 'chestmnist')
    test_loader = load_test_data(dataset_name, batch_size=128)
    
    if model is not None and model_info is not None:
        print(f"开始剪枝攻击实验 (设备: {device})")
        print(f"模型类型: {args.model_type}, 客户端数量: {args.client_num}")
        print(f"密钥矩阵路径: {args.key_matrix_path}")
        
        # 初始化水印重建器
        reconstructor = WatermarkReconstructor(
            key_matrix_dir=args.key_matrix_path, 
            autoencoder_weights_dir=args.autoencoder_dir
        )
        # 设置模型引用（用于水印提取时的参数顺序一致性）
        reconstructor.set_model(model)
        
        # ==================== 水印检测容忍度设置 ====================
        PERF_FAIL_RATIO = 0.5
        # 阈值绝对下限（防止 perf_before 极小时 τ 过小，导致 ΔPCC 跨数据集不可比）
        TAU_ABS = 0.01
        # =========================================================
        print(f"水印检测容忍度设置: {PERF_FAIL_RATIO} (绝对下限 τ_abs={TAU_ABS})")
        # 计算固定阈值τ（基于原始未剪枝模型）
        print("计算固定阈值τ...")
        fixed_tau = calculate_fixed_tau(
            model.state_dict(), reconstructor, test_loader, device,
            perf_fail_ratio=PERF_FAIL_RATIO, model=model, tau_abs=TAU_ABS
        )
        if fixed_tau is None:
            print("❌ 无法计算固定阈值，将使用动态阈值")
        
        # 定义剪枝比例：从0%到100%，步长10%
        pruning_ratios = [i/10.0 for i in range(0, 11)]  # [0.0, 0.1, 0.2, ..., 1.0]
        
        # 存储实验结果
        results = []
        
        # 首先评估原始模型的性能
        original_auc = evaluate_model_auc(model, test_loader, device, dataset_type=dataset_name)
        original_accuracy = evaluate_model_accuracy(model, test_loader, device, dataset_type=dataset_name)
        print(f"原始模型AUC: {original_auc:.4f}, 准确率: {original_accuracy:.4f}")
        
        for ratio in pruning_ratios:
            print(f"\n--- 剪枝比例: {ratio:.0%} ---")
            
            # 对模型进行剪枝
            pruned_model = threshold_pruning(model, ratio)
            
            # 评估剪枝后模型的AUC和准确率
            pruned_auc = evaluate_model_auc(pruned_model, test_loader, device, dataset_type=dataset_name)
            pruned_accuracy = evaluate_model_accuracy(pruned_model, test_loader, device, dataset_type=dataset_name)
            
            print(f"剪枝后模型AUC: {pruned_auc:.4f}, 准确率: {pruned_accuracy:.4f}")
            
            # 评估水印完整性
            # 必须传递 model 对象以确保参数顺序与密钥矩阵生成时一致
            watermark_result = evaluate_watermark_after_pruning(pruned_model, reconstructor, watermark_model=pruned_model)
            
            # 评估ΔPCC
            # 使用原始模型作为基准，比较剪枝前后的性能
            # 必须传递 model 对象以确保参数顺序与密钥矩阵生成时一致
            delta_pcc_result = evaluate_delta_pcc(
                model.state_dict(), pruned_model.state_dict(), reconstructor, test_loader, device,
                perf_fail_ratio=PERF_FAIL_RATIO, fixed_tau=fixed_tau, model=pruned_model,
                tau_abs=TAU_ABS
            )

            # 评估水印区域相似度 sim（剪枝后的水印区域 vs 剪枝前的原始水印区域）
            sim_result = compute_watermark_similarity(
                pruned_model.state_dict(), model.state_dict(),
                reconstructor.key_manager, model=pruned_model
            )
            print_watermark_similarity(sim_result)
            
            # 记录结果
            result = {
                'pruning_ratio': ratio,
                'auc_before': original_auc,
                'auc_after': pruned_auc,
                'accuracy_before': original_accuracy,
                'accuracy_after': pruned_accuracy,
                'accuracy_drop': original_accuracy - pruned_accuracy
            }
            
            if watermark_result is not None:
                result.update({
                    'watermark_integrity': watermark_result['watermark_integrity'],
                    'total_watermark_params': watermark_result['total_watermark_params'],
                    'damaged_watermark_params': watermark_result['damaged_watermark_params']
                })
            else:
                result.update({
                    'watermark_integrity': 0.0,
                    'total_watermark_params': 0,
                    'damaged_watermark_params': 0
                })
            
            # 添加ΔPCC结果
            delta_pcc_default = {
                'perf_before': float('inf'),
                'perf_after': float('inf'),
                'perf_fail': float('inf'),
                'tau': float('inf'),
                'delta_perf': float('inf'),
                'delta_pcc': float('inf'),
                'is_infringement': False,
                'result_text': '评估失败'
            }
            result.update(format_delta_pcc_result(delta_pcc_result, delta_pcc_default))

            # 添加水印区域相似度 sim 结果（含各客户端明细）
            result.update(format_watermark_similarity(sim_result))
            if sim_result:
                result['wm_sim_per_client_detail'] = sim_result.get('wm_sim_per_client_detail', {})
            
            results.append(result)
            
            # 根据数据集类型调整输出格式
            sim_str = f"{result['wm_sim']:.6f}" if result.get('wm_sim') is not None else "N/A"
            if dataset_name == 'chestmnist':
                print(f"剪枝{ratio:.0%}: AUC{pruned_auc:.4f} [主要] | 准确率{pruned_accuracy:.4f} [参考] | 水印完整性{result['watermark_integrity']:.2%} | ΔPCC{result['delta_pcc']:.6f} | sim{sim_str} | {result['result_text']}")
            else:
                print(f"剪枝{ratio:.0%}: AUC{pruned_auc:.4f} [参考] | 准确率{pruned_accuracy:.4f} [主要] | 水印完整性{result['watermark_integrity']:.2%} | ΔPCC{result['delta_pcc']:.6f} | sim{sim_str} | {result['result_text']}")
        
        # 收集各客户端的 sim 列（按客户端号升序）
        client_ids = sorted({
            int(k[len('wm_sim_c'):])
            for r in results
            for k in r.keys()
            if k.startswith('wm_sim_c')
        })

        # 根据数据集类型调整总结表格格式
        print(f"\n{'='*90}")
        print("实验结果总结")
        print(f"{'='*90}")

        if dataset_name == 'chestmnist':
            header = (f"{'剪枝%':<6} {'AUC[主要]':<10} {'准确率[参考]':<10} "
                      f"{'水印完整性%':<13} {'ΔPCC':<10} {'sim':<9}")
            header += ''.join(f"{'sim_C'+str(c):<10}" for c in client_ids)
            header += f"{'侵权判断':<8}"
            print(header)
            print("-" * (80 + 10 * len(client_ids)))

            for result in results:
                sim_str = f"{result['wm_sim']:.6f}" if result.get('wm_sim') is not None else "N/A"
                line = (f"{result['pruning_ratio']:>4.0%} "
                        f"{result['auc_after']:>8.4f} "
                        f"{result['accuracy_after']:>8.4f} "
                        f"{result['watermark_integrity']:>11.2%} {result['delta_pcc']:>10.6f} "
                        f"{sim_str:>9}")
                for c in client_ids:
                    v = result.get(f'wm_sim_c{c}')
                    line += f"{(f'{v:.6f}' if v is not None else 'N/A'):>10}"
                line += f" {result['result_text']:>6}"
                print(line)
        else:
            header = (f"{'剪枝%':<6} {'AUC[参考]':<10} {'准确率[主要]':<10} "
                      f"{'水印完整性%':<13} {'ΔPCC':<10} {'sim':<9}")
            header += ''.join(f"{'sim_C'+str(c):<10}" for c in client_ids)
            header += f"{'侵权判断':<8}"
            print(header)
            print("-" * (80 + 10 * len(client_ids)))

            for result in results:
                sim_str = f"{result['wm_sim']:.6f}" if result.get('wm_sim') is not None else "N/A"
                line = (f"{result['pruning_ratio']:>4.0%} "
                        f"{result['auc_after']:>8.4f} "
                        f"{result['accuracy_after']:>8.4f} "
                        f"{result['watermark_integrity']:>11.2%} {result['delta_pcc']:>10.6f} "
                        f"{sim_str:>9}")
                for c in client_ids:
                    v = result.get(f'wm_sim_c{c}')
                    line += f"{(f'{v:.6f}' if v is not None else 'N/A'):>10}"
                line += f" {result['result_text']:>6}"
                print(line)
        
        # 保存实验结果
        print("\n保存实验结果...")
        save_pruning_results(results, model_info)
            
    else:
        print("主任务模型加载失败")

if __name__ == '__main__':
    main()
