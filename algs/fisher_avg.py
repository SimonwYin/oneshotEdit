import copy
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from nngeometry.metrics import FIM
from nngeometry.object import PMatKFAC, PMatDiag, PVector
from utils.compute_accuracy import test_img

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def _progress(iterable, **kwargs):
    if tqdm is None:
        return iterable
    return tqdm(iterable, dynamic_ncols=True, ascii=True, **kwargs)


def get_dot_product(F_mat_list,w, p):
    n = len(F_mat_list)
    v = F_mat_list[0].mv(w)
    v = v.__rmul__(1/p[0])
    for i in range(1,n):
        x = F_mat_list[i].mv(w)
        x = x.__rmul__(1/p[i])
        v = v.__add__(x)
    return v


def element_mul(self, other):
        if self.dict_repr is not None and other.dict_repr is not None:
            v_dict = dict()
            for l_id, l in self.layer_collection.layers.items():
                if l.bias is not None:
                    v_dict[l_id] = (self.dict_repr[l_id][0]*
                                    other.dict_repr[l_id][0],
                                    self.dict_repr[l_id][1]*
                                    other.dict_repr[l_id][1])
                else:
                    v_dict[l_id] = (self.dict_repr[l_id][0]*
                                    other.dict_repr[l_id][0],)
            return PVector(self.layer_collection, dict_repr=v_dict)
        elif self.vector_repr is not None and other.vector_repr is not None:
            return PVector(self.layer_collection,
                           vector_repr=self.vector_repr+other.vector_repr)
        else:
            return PVector(self.layer_collection,
                           vector_repr=(self.get_flat_representation() +
                                        other.get_flat_representation()))
            
def inv_sqrt(self,epsilon):

        if self.dict_repr is not None:
            v_dict = dict()
            for l_id, l in self.layer_collection.layers.items():
                if l.bias:
                    v_dict[l_id] = (1/torch.sqrt(self.dict_repr[l_id][0] + epsilon),
                                    1/torch.sqrt(self.dict_repr[l_id][1] + epsilon))
                else:
                    v_dict[l_id] = (1/torch.sqrt(self.dict_repr[l_id][0] + epsilon),)
            return PVector(self.layer_collection, dict_repr=v_dict)
        else:
            return PVector(self.layer_collection,
                           vector_repr=1/torch.sqrt(self.vector_repr + epsilon))



def one_shot_fisher_kfac(net_glob, F_kfac_list, grad, p, dataset_val, args_fisher, args):
    if (F_kfac_list and
            (getattr(F_kfac_list[0], 'is_pointpillars_kfac', False) or
             getattr(F_kfac_list[0], 'is_yolo_detection_kfac', False))):
        w = parameters_to_vector(net_glob.parameters()).detach().clone()
        initial_w = w.clone()
        net_glob_copy = copy.deepcopy(net_glob)
        is_yolo_detection = getattr(
            F_kfac_list[0], 'is_yolo_detection_kfac', False)
        eta = float(args_fisher.get(
            'eta', args.get('pointpillars_kfac_lr', 0.0005)))
        damping = float(args_fisher.get('damping', 0.01))
        if eta <= 0:
            raise ValueError('KFAC server learning rate must be positive.')
        if damping <= 0:
            raise ValueError('KFAC server damping must be positive.')
        progress_desc = ('FedFisher YOLO detection KFAC optimize'
                         if is_yolo_detection
                         else 'FedFisher PointPillars KFAC optimize')
        steps = args_fisher['T']
        eval_interval = args_fisher.get('eval_interval', 0)
        momentum = torch.zeros_like(w)
        variance = torch.zeros_like(w)
        best_parameters = w.clone()
        initial_val = args.pop('_yolo_kfac_initial_val', None)
        best_acc = float(initial_val) if initial_val is not None else -1.0
        best_step = 0 if initial_val is not None else None
        evaluated = initial_val is not None
        with torch.no_grad():
            for step in _progress(
                    range(steps), desc=progress_desc,
                    unit='step'):
                fisher_product = F_kfac_list[0].mv_flat(w).__rmul__(1 / p[0])
                for i in range(1, len(F_kfac_list)):
                    fisher_product.add_(
                        F_kfac_list[i].mv_flat(w).__rmul__(1 / p[i]))
                update = fisher_product - grad
                if step == 0 and is_yolo_detection:
                    residual_to_grad = (
                        update.norm() / grad.norm().clamp_min(1e-12)).item()
                    residual_to_weights = (
                        update.norm() / w.norm().clamp_min(1e-12)).item()
                    fisher_grad_cosine = (
                        torch.dot(fisher_product, grad) /
                        (fisher_product.norm() * grad.norm()).clamp_min(1e-12)
                    ).item()
                    print('[YOLO KFAC initial residual] '
                          f'norm={update.norm().item():.6e} '
                          f'relative_to_grad={residual_to_grad:.6e} '
                          f'relative_to_weights={residual_to_weights:.6e} '
                          f'Fisher_w_vs_grad_cosine={fisher_grad_cosine:.6f}')
                momentum = update + 0.9 * momentum
                variance = update.square() + 0.99 * variance
                w = w - eta * momentum / torch.sqrt(variance + damping)
                if eval_interval and ((step + 1) % eval_interval == 0 or
                                      step == steps - 1):
                    vector_to_parameters(w, net_glob_copy.parameters())
                    acc, loss = test_img(
                        net_glob_copy, dataset_val, args, verbose=False)
                    evaluated = True
                    if float(acc) > best_acc:
                        best_acc = float(acc)
                        best_parameters = w.clone()
                        best_step = step + 1
                    if is_yolo_detection:
                        current_relative_delta = (
                            (w - initial_w).norm() /
                            initial_w.norm().clamp_min(1e-12)).item()
                        print('[YOLO KFAC validation] '
                              f'step={step + 1} mAP50={float(acc):.4f}% '
                              f'relative_l2={current_relative_delta:.6e} '
                              f'best_step={best_step} '
                              f'best_mAP50={best_acc:.4f}%')
                    else:
                        print('Val Test Acc: ', acc,
                              ' Val Test Loss: ', loss)
        result = best_parameters if evaluated else w
        delta = result - initial_w
        relative_delta = (delta.norm() /
                          initial_w.norm().clamp_min(1e-12)).item()
        update_name = ('YOLO detection KFAC update' if is_yolo_detection
                       else 'PointPillars KFAC update')
        if is_yolo_detection:
            print(f'[{update_name}] '
                  f'finite={bool(torch.isfinite(result).all())} '
                  f'relative_l2={relative_delta:.6e} '
                  f'max_abs={delta.abs().max().item():.6e} '
                  f'selected_step={best_step} '
                  f'best_server_mAP50={best_acc:.4f}%')
        else:
            print(f'[{update_name}] '
                  f'finite={bool(torch.isfinite(result).all())} '
                  f'relative_l2={relative_delta:.6e} '
                  f'max_abs={delta.abs().max().item():.6e}')
        if not torch.isfinite(result).all():
            raise FloatingPointError(
                f'{update_name} produced non-finite parameters.')
        return result

    # >>> 【核心修复】：为 ResNet 强制降低全局融合的 Adam 学习率 <<<
    if 'resnet' in args.get('model', '').lower():
        args_fisher['eta'] = 0.001
    if 'yolo' in args.get('model', '').lower():
        args_fisher['eta'] = 0.001  # 给 YOLO 使用更小的学习率以防爆炸

    w = PVector.from_model(net_glob)
    w_avg = PVector.from_model(net_glob)
    net_glob_copy = copy.deepcopy(net_glob)
    eta = args_fisher['eta']
    T = args_fisher['T']
    eval_interval = args_fisher.get('eval_interval', 100)
    test_acc_tracker = []
    test_acc_i_max = -1.0                                # 将最高准确率设为-1，确保 0.0 也能通过判断
    best_parameters = w_avg.get_flat_representation()    # 赋予一个初始兜底的参数，防止一次循环都没命中
    
    with torch.no_grad():
                
        mom = w.__rmul__(0)
        delta = w.__rmul__(0)

        ### Using Adam optimizer for the global optimization in FedFisher(K-FAC)
        for k in _progress(range(T), desc='FedFisher KFAC optimize', unit='step'):

            v = get_dot_product(F_kfac_list,w,p)
            v = v.__sub__(grad)
            mom = v.__add__(mom.__rmul__(0.9))
            delta = element_mul(v, v).__add__(delta.__rmul__(0.99))
            v = element_mul(mom, inv_sqrt(delta,0.01))
            v = v.__rmul__(eta)
            w = w.__sub__(v)

            if eval_interval and ((k + 1) % eval_interval == 0 or k == T - 1):
                w_vec_estimate = w.get_flat_representation()
                vector_to_parameters(w_vec_estimate,net_glob_copy.parameters())
                test_acc_i, test_loss_i = test_img(net_glob_copy, dataset_val, args, verbose=False)
                if(test_acc_i > test_acc_i_max):
                  test_acc_i_max = test_acc_i
                  best_parameters = w_vec_estimate

                print ("Val Test Acc: ", test_acc_i, " Val Test Loss: ", test_loss_i)
                test_acc_tracker.append(test_acc_i)

        if not test_acc_tracker:
            best_parameters = w.get_flat_representation()

    return best_parameters


def one_shot_fisher_diag(net_glob, F_weight_sum, grad_avg, p, dataset_val, args_fisher, args):

    # >>> 【核心修复】：为 ResNet 强制降低全局融合的 Adam 学习率 <<<
    if 'resnet' in args.get('model', '').lower():
        args_fisher['eta'] = 0.001
    if 'yolo' in args.get('model', '').lower():
        args_fisher['eta'] = 0.0001  # 给 YOLO 使用更小的学习率以防爆炸

    net_glob_copy = copy.deepcopy(net_glob)
    initial_w = parameters_to_vector(
        net_glob.parameters()).detach().clone()
    w = initial_w.clone()
    T = args_fisher['T']
    eval_interval = args_fisher.get('eval_interval', 100)
    is_yolo_detection = args.get('model', '').lower().startswith('yolov8')
    initial_val = args_fisher.get('initial_val')
    test_acc_i_max = float(initial_val) if initial_val is not None else -1.0
    best_parameters = initial_w.clone()
    best_step = 0 if initial_val is not None else None
    evaluated = initial_val is not None

    with torch.no_grad():

        mom = 0*w
        delta = 0*w

        ### Using Adam optimizer for the global optimization in FedFisher(Diag)
        for k in _progress(range(T), desc='FedFisher Diag optimize', unit='step'):
            v = F_weight_sum*w - grad_avg
            mom = v + mom*0.9
            delta = v*v + delta*0.99
            w = w - args_fisher['eta']*mom*1/(torch.sqrt(delta) + 0.01)

            if eval_interval and ((k + 1) % eval_interval == 0 or k == T - 1):

                w_vec_estimate = w
                vector_to_parameters(w_vec_estimate,net_glob_copy.parameters())
                test_acc_i, test_loss_i = test_img(net_glob_copy, dataset_val, args, verbose=False)
                evaluated = True
                if(test_acc_i > test_acc_i_max):
                    test_acc_i_max = float(test_acc_i)
                    best_parameters = w.clone()
                    best_step = k + 1

                if is_yolo_detection:
                    relative_delta = (
                        (w - initial_w).norm() /
                        initial_w.norm().clamp_min(1e-12)).item()
                    print('[YOLO Diag validation] '
                          f'step={k + 1} mAP50={float(test_acc_i):.4f}% '
                          f'relative_l2={relative_delta:.6e} '
                          f'best_step={best_step} '
                          f'best_mAP50={test_acc_i_max:.4f}%')
                else:
                    print("Val Test Acc: ", test_acc_i,
                          " Val Test Loss: ", test_loss_i)

        result = best_parameters if evaluated and eval_interval else w

    if is_yolo_detection:
        update = result - initial_w
        relative_delta = (
            update.norm() / initial_w.norm().clamp_min(1e-12)).item()
        print('[YOLO detection Diag update] '
              f'finite={bool(torch.isfinite(result).all())} '
              f'relative_l2={relative_delta:.6e} '
              f'max_abs={update.abs().max().item():.6e} '
              f'selected_step={best_step} '
              f'best_server_mAP50={test_acc_i_max:.4f}%')
    if not torch.isfinite(result).all():
        raise FloatingPointError(
            'FedFisher Diag produced non-finite parameters.')
    return result
