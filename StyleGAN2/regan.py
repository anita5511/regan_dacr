import torch
import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn


class Regan_training(nn.Module):
    """
    DACR: Discriminator-Anchored Connectivity Reconfiguration (corrected).

    Design (the two fixes that make it actually work):

      1. The prune/regrow PHASE is driven by the SAME fixed clock `g` as the
         original Re-GAN paper. This GUARANTEES the mechanism engages every
         cycle -- it can never silently no-op the way the threshold-gated
         version did. After warmup: sparse for g iters, dense for g iters, ...

      2. The discriminator signal does NOT gate whether pruning happens; it
         only MODULATES the sparsity LEVEL `k`, using a self-centering
         (relative) statistic so it works at any absolute range:

             r_fast = EMA_fast( mean(sign(D(real))) )
             r_slow = EMA_slow( r_fast )            # slow baseline
             err    = r_fast - r_slow               # relative overfitting
             k <- clip(k + ctrl_beta * err, k_min, k_max)   when |err| > band

         r_fast rising above its own slow baseline => D overfitting harder =>
         prune a bit more next sparse phase. Falling => prune a bit less.

    All four DACR knobs (k_min, k_max, ctrl_beta, band) have fixed principled
    defaults and are NOT meant to be tuned. `sparsity` and `g` keep the paper's
    published values.
    """

    def __init__(self, model, sparsity, train_on_sparse=False,
                 k_min=0.05, k_max=0.40, ctrl_beta=0.25, band=0.03,
                 gamma_fast=0.01, gamma_slow=0.001):
        super(Regan_training, self).__init__()

        self.model = model
        self.sparsity = float(sparsity)          # runtime (adaptive) sparsity level
        self.train_on_sparse = train_on_sparse

        # -------- DACR controller state (level modulation only) --------
        self.k_min = k_min
        self.k_max = k_max
        self.ctrl_beta = ctrl_beta               # sparsity-level adaptation gain
        self.band = band                         # deadzone on relative signal
        self.gamma_fast = gamma_fast
        self.gamma_slow = gamma_slow
        self.r_fast = 0.0
        self.r_slow = 0.0
        self.r_t = 0.0                           # alias of r_fast, for logging
        self.phase = 'dense'
        # ---------------------------------------------------------------

        self.layers = []
        self.masks = []
        layers = list(self.model.named_parameters())
        for i in range(0, len(layers)):
            w = layers[i]
            if "to_rgb" not in w[0]:
                self.layers.append(w[1])
        self.reset_masks()

    def get_latent(self, input):
        return self.model.style(input)

    def mean_latent(self, n_latent):
        latent_in = torch.randn(
            n_latent, self.model.style_dim, device=self.model.input.input.device
        )
        latent = self.model.style(latent_in).mean(0, keepdim=True)
        return latent

    def reset_masks(self):
        self.masks = []
        for w in self.layers:
            mask_w = torch.ones_like(w, dtype=bool)
            self.masks.append(mask_w)
        return self.masks

    # ------------------------------------------------------------------
    # DACR: observe D's overfitting state. Call EVERY iteration with D's
    # logits on real images. Self-centering: tracks fast vs slow EMA.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def observe(self, real_pred):
        r = torch.sign(real_pred).mean().item()                  # in [-1, 1]
        self.r_fast = (1.0 - self.gamma_fast) * self.r_fast + self.gamma_fast * r
        self.r_slow = (1.0 - self.gamma_slow) * self.r_slow + self.gamma_slow * self.r_fast
        self.r_t = self.r_fast
        return self.r_fast

    # ------------------------------------------------------------------
    # DACR: modulate the sparsity LEVEL only (never gates phase).
    # Called at the start of each sparse phase, before update_masks().
    # ------------------------------------------------------------------
    def controller_step(self):
        err = self.r_fast - self.r_slow                          # relative overfitting
        if abs(err) > self.band:
            self.sparsity = float(
                min(self.k_max, max(self.k_min, self.sparsity + self.ctrl_beta * err))
            )
        return self.sparsity

    def update_masks(self, k=None):
        k = self.sparsity if k is None else k
        k = float(min(0.95, max(0.0, k)))                        # guard quantile arg
        for i, w in enumerate(self.layers):
            q_w = torch.quantile(torch.abs(w), q=k)
            mask_w = torch.where(torch.abs(w) < q_w, True, False)
            self.masks[i] = mask_w

    def turn_training_mode(self, mode):
        if mode == 'dense':
            self.train_on_sparse = False
            self.reset_masks()                                   # grown connections free again
        else:
            self.train_on_sparse = True
            self.update_masks()                                  # uses current adaptive self.sparsity
        self.phase = mode

    def apply_masks(self):
        for w, mask_w in zip(self.layers, self.masks):
            w.data[mask_w] = 0
            if w.grad is not None:
                w.grad.data[mask_w] = 0

    def forward(self, x, return_latents=False,
        inject_index=None,
        truncation=1,
        truncation_latent=None,
        input_is_latent=False,
        noise=None,
        randomize_noise=True,):
        return self.model(x, return_latents,
        inject_index,
        truncation,
        truncation_latent,
        input_is_latent,
        noise,
        randomize_noise)