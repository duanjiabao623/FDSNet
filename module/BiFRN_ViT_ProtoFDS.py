import torch
import torch.nn as nn
import torch.nn.functional as F
from module.backbones.vision_transformer import VisionTransformer


class BiFRN_Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.r = nn.Parameter(torch.zeros(1))
        self.scale = nn.Parameter(torch.FloatTensor([15.0]))

    def forward(self, query, support):
        # query: [Nq, C, H, W]
        Nq, C, H, W = query.shape
        HW = H * W

        Q = query.view(Nq, C, HW)
        Q = F.normalize(Q, dim=1)

        if support.dim() == 6:
            _, Way, Shot, _, _, _ = support.shape
            S = support.view(Nq, Way, C, Shot * HW)
            S = F.normalize(S, dim=2)
        else:
            Way, Shot, _, _, _ = support.shape
            S = support.view(Way, C, Shot * HW)
            S = F.normalize(S, dim=1)

        logits = []
        rho = torch.exp(self.r)

        for c in range(Way):
            if support.dim() == 6:
                S_c = S[:, c, :, :]  # [Nq, C, Shot*HW]
            else:
                S_c = S[c].unsqueeze(0).expand(Nq, -1, -1)

            S_c_T = S_c.transpose(1, 2)  # [Nq, Shot*HW, C]
            S_T_S = torch.bmm(S_c_T, S_c)
            inv_S = torch.inverse(S_T_S + rho * torch.eye(Shot * HW, device=Q.device).unsqueeze(0))
            w_forward = torch.bmm(torch.bmm(inv_S, S_c_T), Q)
            Q_hat = torch.bmm(S_c, w_forward)
            dist_QS = torch.mean((Q - Q_hat) ** 2, dim=1).sum(dim=1)  # [Nq]

            Q_T = Q.transpose(1, 2)  # [Nq, HW, C]
            Q_T_Q = torch.bmm(Q_T, Q)
            inv_Q = torch.inverse(Q_T_Q + rho * torch.eye(HW, device=Q.device).unsqueeze(0))
            w_reverse = torch.bmm(torch.bmm(inv_Q, Q_T), S_c)
            S_hat = torch.bmm(Q, w_reverse)
            dist_SQ = torch.mean((S_c - S_hat) ** 2, dim=1).sum(dim=1)  # [Nq]

            dist_bifrn = dist_QS + dist_SQ
            logits.append(-self.scale * dist_bifrn)

        logits = torch.stack(logits, dim=1)  # [Nq, Way]
        return logits


class Guided_FDS(nn.Module):

    def __init__(self, conv_size=768, nt_num=5):
        super().__init__()
        self.nt_num = nt_num
        self.conv_size = conv_size
        self.min = 0.5
        self.max = 5.0
        self.momentum = 0.5

        # ================= [消融实验控制] =================
        # 'ema'
        # 'class_ema'
        # 'constant'
        # 'learnable'
        self.variance_mode = 'constant'


        self.register_buffer('running_var', torch.ones(1, self.conv_size, 1, 1))
        self.register_buffer('class_running_var', torch.ones(5, self.conv_size, 1, 1))
        self.learnable_var = nn.Parameter(torch.ones(1, self.conv_size, 1, 1))

        self.attention_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.conv_size, self.nt_num),
            nn.Softmax(dim=1)
        )

        self.sigma_q_list = nn.ModuleList([
            nn.Conv1d(self.conv_size, self.conv_size, 1, groups=self.conv_size, bias=False) for _ in range(self.nt_num)
        ])
        self.sigma_s_list = nn.ModuleList([
            nn.Conv1d(self.conv_size, self.conv_size, 1, groups=self.conv_size, bias=False) for _ in range(self.nt_num)
        ])
        for i in range(self.nt_num):
            nn.init.constant_(self.sigma_q_list[i].weight, 1.0)
            nn.init.constant_(self.sigma_s_list[i].weight, 1.0)
            self.sigma_q_list[i].weight.requires_grad = False
            self.sigma_s_list[i].weight.requires_grad = False

    def update_alpha(self, alpha, t):
        C = self.conv_size
        alpha_f32 = alpha.view(1, C, 1, 1).float()
        t_f32 = t.view(-1, C, 1, 1).float()

        mean = 0.0

        # ================= [四种方差估算策略] =================
        if self.variance_mode == 'constant':
            variance = 1.0

        elif self.variance_mode == 'ema':
            if self.training and t_f32.size(0) > 1:
                batch_var = torch.var(t_f32.detach(), dim=0, keepdim=True)
                self.running_var = 0.9 * self.running_var + 0.1 * batch_var
            variance = self.running_var + 1e-4

        elif self.variance_mode == 'class_ema':
            if self.training and t_f32.size(0) > 1:
                batch_var = torch.var(t_f32.detach(), dim=0, keepdim=True)
                self.class_running_var = 0.9 * self.class_running_var + 0.1 * batch_var
            variance = self.class_running_var.mean(dim=0, keepdim=True) + 1e-4

        elif self.variance_mode == 'learnable':
            variance = torch.abs(self.learnable_var) + 1e-4

        denominator = (8 * alpha_f32 * alpha_f32) + 1e-4
        alpha1 = torch.exp(mean / (2 * variance) + (4 * mean * alpha_f32 + variance) / denominator)
        alpha2 = torch.exp((- 2 * mean * alpha_f32 - variance) / (4 * variance * variance))

        return (alpha_f32 * alpha1 * (alpha2 + t_f32)).float()

    def get_max_position(self, alpha):

        return torch.mean(1 - torch.exp(-1.0 / (4.0 * alpha * alpha)), dim=(1, 2, 3), keepdim=True)

    def calculate_push_pull(self, alpha1, alpha2, t):

        pos1 = self.get_max_position(alpha1.view(1, -1, 1, 1))
        pos2 = self.get_max_position(alpha2.view(1, -1, 1, 1))
        if pos1.mean() <= pos2.mean():
            return self.update_alpha(alpha1, t), self.update_alpha(alpha2, -t), self.update_alpha(alpha1,-t), self.update_alpha(alpha2, t)
        else:
            return self.update_alpha(alpha1, -t), self.update_alpha(alpha2, t), self.update_alpha(alpha1,t), self.update_alpha(lpha2, -t)

    def transform(self, query, support, prob_proto):
        out_queries, out_supports = [], []

        attn_w_q = self.attention_net(query)
        Way, Shot, C, H, W = support.shape
        support_flat = support.view(Way * Shot, C, H, W)
        attn_w_s = self.attention_net(support_flat)

        with torch.no_grad():
            q_mean_ch = query.mean(dim=(2, 3), keepdim=True)  # [Nq, C, 1, 1]
            s_mean_c = support.mean(dim=(1, 3, 4))  # [Way, C]
            virtual_s_mean = torch.matmul(prob_proto, s_mean_c).view(-1, self.conv_size, 1, 1)  # [Nq, C, 1, 1]
            tau = torch.abs(q_mean_ch - virtual_s_mean)  # [Nq, C, 1, 1]
            dynamic_t = (tau / 2.0).clamp(max=0.15)  # [Nq, C, 1, 1]
            push_weight = torch.sigmoid(tau * 5.0)
            pull_weight = 1.0 - push_weight

            for i in range(self.nt_num):
                curr_sigma_q, curr_sigma_s = self.sigma_q_list[i], self.sigma_s_list[i]
                q_push, s_push, q_pull, s_pull = self.calculate_push_pull(curr_sigma_q.weight.data,
                                                                          curr_sigma_s.weight.data, dynamic_t)

                new_q_alpha = push_weight * q_push + pull_weight * q_pull
                new_s_alpha = push_weight * s_push + pull_weight * s_pull

                if self.training:
                    batch_mean_q = new_q_alpha.mean(dim=0).view_as(curr_sigma_q.weight.data)
                    batch_mean_s = new_s_alpha.mean(dim=0).view_as(curr_sigma_s.weight.data)

                    curr_sigma_q.weight.data = self.momentum * curr_sigma_q.weight.data + (
                                1 - self.momentum) * batch_mean_q
                    curr_sigma_s.weight.data = self.momentum * curr_sigma_s.weight.data + (
                                1 - self.momentum) * batch_mean_s

                    curr_sigma_q.weight.data = curr_sigma_q.weight.data.clamp(min=self.min, max=self.max)
                    curr_sigma_s.weight.data = curr_sigma_s.weight.data.clamp(min=self.min, max=self.max)
                q_weight = new_q_alpha.clamp(min=self.min, max=self.max)  # [Nq, C, 1, 1]
                s_weight = new_s_alpha.clamp(min=self.min, max=self.max)  # [Nq, C, 1, 1]

                q_b = 1 - torch.exp(-1.0 * query * q_weight)  # [Nq, C, H, W]
                s_weight_expanded = s_weight.view(-1, 1, 1, self.conv_size, 1, 1)  # [Nq, 1, 1, C, 1, 1]
                s_b = 1 - torch.exp(-1.0 * support.unsqueeze(0) * s_weight_expanded)  # [Nq, Way, Shot, C, H, W]

                out_queries.append(q_b)
                out_supports.append(s_b)

            query_tensor = torch.stack(out_queries, dim=1)  # [Nq, 5, C, H, W]
            support_tensor = torch.stack(out_supports, dim=3)  # [Nq, Way, Shot, 5, C, H, W]

        attn_w_q = attn_w_q.view(-1, self.nt_num, 1, 1, 1)  # [Nq, 5, 1, 1, 1]
        attn_w_s = attn_w_s.view(1, Way, Shot, self.nt_num, 1, 1, 1)  # [1, Way, Shot, 5, 1, 1, 1]

        final_query = (query_tensor * attn_w_q).sum(dim=1)  # [Nq, C, H, W]
        final_support = (support_tensor * attn_w_s).sum(dim=3)  # [Nq, Way, Shot, C, H, W]

        return final_query, final_support


class BiFRN_ViT_ProtoFDS(nn.Module):
    def __init__(self, way=5, shots=[1, 15], nt_num=5, vit_pretrained_path='',
                 use_fds=True, use_bifrn=True):
        super().__init__()
        self.way = way
        self.shot_num = shots[0]
        self.query_num = shots[1]
        self.use_fds = use_fds
        self.use_bifrn = use_bifrn

        self.feature_extractor = VisionTransformer(
            img_size=[224, 224], patch_size=16, embed_dim=768, depth=12, num_heads=12, drop_path_rate=0.1
        )
        if vit_pretrained_path:
            self.feature_extractor.load_state_dict(torch.load(vit_pretrained_path), strict=False)

        self.guided_fds = Guided_FDS(conv_size=768, nt_num=nt_num)
        self.bifrn_head = BiFRN_Head()

    def forward(self, x):
        out = self.feature_extractor(x)
        if isinstance(out, tuple):
            features = out[0]
        else:
            features = out[:, 1:]
        B, N, C = features.shape
        H = W = int(N ** 0.5)
        features = features.transpose(1, 2).view(B, C, H, W).contiguous()

        support_len = self.way * self.shot_num
        support = features[:support_len].view(self.way, self.shot_num, C, H, W)
        query = features[support_len:]

        q_pooled = query.mean(dim=(2, 3))
        s_pooled = support.mean(dim=(1, 3, 4))
        q_pooled = F.normalize(q_pooled, dim=-1)
        s_pooled = F.normalize(s_pooled, dim=-1)


        logits_proto = torch.mm(q_pooled, s_pooled.t()) * 15.0


        if not self.use_fds and not self.use_bifrn:
            return logits_proto, logits_proto


        prob_proto = F.softmax(logits_proto, dim=1)
        if self.use_fds:
            query_fds, support_fds = self.guided_fds.transform(query, support, prob_proto)
        else:

            query_fds = query
            support_fds = support


        if self.use_bifrn:
            logits_bifrn = self.bifrn_head(query_fds, support_fds)
        else:
            logits_bifrn = logits_proto

        return logits_proto, logits_bifrn

    def get_tsne_features(self, x):
        out = self.feature_extractor(x)
        if isinstance(out, tuple):
            features = out[0]
        else:
            features = out[:, 1:]

        B, N, C = features.shape
        H = W = int(N ** 0.5)
        features = features.transpose(1, 2).view(B, C, H, W).contiguous()

        support_len = self.way * self.shot_num
        support = features[:support_len].view(self.way, self.shot_num, C, H, W)
        query = features[support_len:]

        q_pooled = query.mean(dim=(2, 3))
        s_pooled = support.mean(dim=(1, 3, 4))

        query_base_features = q_pooled.clone().detach().cpu().numpy()

        q_pooled_norm = F.normalize(q_pooled, dim=-1)
        s_pooled_norm = F.normalize(s_pooled, dim=-1)
        logits_proto = torch.mm(q_pooled_norm, s_pooled_norm.t()) * 15.0
        prob_proto = F.softmax(logits_proto, dim=1)

        query_fds, _ = self.guided_fds.transform(query, support, prob_proto)

        query_fds_features = query_fds.mean(dim=(2, 3)).clone().detach().cpu().numpy()

        return query_base_features, query_fds_features