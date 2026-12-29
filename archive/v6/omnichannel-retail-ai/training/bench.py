from models.network import *
import time

torch.set_num_threads(4)
for dev in ["mps", "cpu"]:
    if dev == "mps" and not torch.backends.mps.is_available():
        continue
    for v in ["full", "gru"]:
        m = Journey(v).to(dev)
        opt = torch.optim.AdamW(m.parameters())
        x = torch.ones(4096, K, len(FIELDS), device=dev)
        x[:, :3] = 0
        for j in range(2):
            t = time.time()
            for i in range(8):
                opt.zero_grad()
                loss = m(x).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            print(dev, v, loss.item(), int(len(x) * 8 / (time.time() - t)), flush=True)
