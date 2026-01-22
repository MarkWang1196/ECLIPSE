from desilofhe import Engine
import math
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

def sign(x, relinearization_key, engine):
    # Polynomial approximation p(x) = p_{7,2}(p_{7,1}(x))
    p71 = [
        3.60471572275560 * 10**-36,
        7.30445164958251,
        -5.05471704202722 * 10**-35,
        -3.46825871108659 * 10,
        1.16564665409095 * 10**-34,
        5.98596518298826 * 10,
        -6.54298492839531 * 10**-35,
        -3.18755225906466 * 10,
    ]
    p72 = [
        -9.46491402344260 * 10**-49,
        2.40085652217597,
        6.41744632725342 * 10**-48,
        -2.63125454261783,
        -7.25338564676814 * 10**-48,
        1.54912674773593,
        2.06916466421812 * 10**-48,
        -3.31172956504304 * 10**-1,
    ]

    # compute y = p_{7,1}(x)
    y = engine.evaluate_polynomial(x, p71, relinearization_key)

    # compute p_{7,2}(p_{7,1}(x))
    return engine.evaluate_polynomial(y, p72, relinearization_key)

def fhe_max(a, b, relinearization_key, engine):
    # max(a, b) = 0.5 * (a + b + (a - b) * sign(a - b))

    # compute a - b
    subtracted = engine.subtract(a, b)

    # compute sign(a - b)
    subtracted_sign = sign(subtracted, relinearization_key, engine)

    # compute (a - b) * sign(a - b)
    multiplied = engine.multiply(
        subtracted, subtracted_sign, relinearization_key
    )

    # compute a + b + (a - b) * sign(a - b)
    added = engine.add(multiplied, engine.add(a, b))

    # compute 0.5 * (a + b + (a - b) * sign(a - b))
    result = engine.multiply(added, 0.5)

    return result

def quick_max(
    a, n, rotation_key, relinearization_key, conjugation_key, bootstrap_key, engine
):  # n power of 2, with 2n < N
    log2n = int(math.log2(n))

    right_rotated = engine.rotate(a, rotation_key, n)
    added = engine.add(a, right_rotated)

    mask = [1] * n

    for i in range(log2n):
        left_rotated = engine.rotate(added, rotation_key, -(2**i))
        temp = fhe_max(added, left_rotated, relinearization_key, engine)

        # bootstrap
        temp = engine.bootstrap(
            temp, relinearization_key, conjugation_key, bootstrap_key
        )
        added = temp

    # multiply times the mask to keep only n elements
    multiplied = engine.multiply(added, mask)
    return multiplied

def argmax(
    a, n, rotation_key, relinearization_key, conjugation_key, bootstrap_key, engine
):  # n power of 2, with 2n < N
    # compute the quick_max
    a_max = quick_max(
        a, n, rotation_key, relinearization_key, conjugation_key, bootstrap_key, engine
    )

    # compute differences between the elements in a and the a_max (containing the max value)
    diff_values = engine.subtract(a, a_max)

    # then compute their sign (0 if 0, 1 if positive, -1 if negative)
    # in our case we only have 0 and -1 values
    sign_values = sign(diff_values, relinearization_key, engine)

    # finally convert -1 into 0, and convert 0 into 1, by computing (sign + 1)
    # use a mask so the trash values after the n-th coefficient remain equal to 0
    mask = [1] * n
    output = engine.add(sign_values, mask)

    return output

def quick_max_N(
    a, n, rotation_key, relinearization_key, conjugation_key, bootstrap_key, engine
):  # n power of 2, with 2n < N
    log2n = int(math.log2(n))

    # right_rotated = engine.rotate(a, rotation_key, n)
    # added = engine.add(a, right_rotated)
    added = a

    mask = [1] * n

    for i in range(log2n):
        left_rotated = engine.rotate(added, rotation_key, -(2**i))
        temp = fhe_max(added, left_rotated, relinearization_key, engine)

        # bootstrap
        temp = engine.bootstrap(
            temp, relinearization_key, conjugation_key, bootstrap_key
        )
        added = temp

    # multiply times the mask to keep only n elements
    multiplied = engine.multiply(added, mask)
    return multiplied

def argmax_multctx(
    a, n, rotation_key, relinearization_key, conjugation_key, bootstrap_key, engine
):
    ctx_num = len(a)
    a_max = a[0]
    for i in range(1, ctx_num):
        a_max = fhe_max(a_max, a[i], relinearization_key, engine)
        a_max = engine.bootstrap(
            a_max, relinearization_key, conjugation_key, bootstrap_key
        )
    a_max = quick_max_N(
        a_max, n, rotation_key, relinearization_key, conjugation_key, bootstrap_key, engine
    )
    # decrypt_test = engine.decrypt(a_max, secret_key)
    # print(f"intermediate quick_max decryption test: {decrypt_test[:4]}")
    output = []
    for i in range(ctx_num):
        diff_value = engine.subtract(a[i], a_max)
        sign_value = sign(diff_value, relinearization_key, engine)
        # output.append(sign_value)
        output.append(engine.multiply(engine.add(sign_value, [1]*n), 0.5))

    return output

# engine = Engine(use_bootstrap=True, mode="gpu")
# secret_key = engine.create_secret_key()
# public_key = engine.create_public_key(secret_key)
# rotation_key = engine.create_rotation_key(secret_key)
# relinearization_key = engine.create_relinearization_key(secret_key)
# conjugation_key = engine.create_conjugation_key(secret_key)
# bootstrap_key = engine.create_bootstrap_key(secret_key, stage_count=3)

# # read_f = pd.read_csv("../test_data/draft_logits_pos_52.csv", usecols=["logit_value"]).to_numpy()
# read_f = pd.read_csv("../error_data/error_logits_66.csv", usecols=["logit_value"]).to_numpy()
# n = len(read_f)
# data = read_f.flatten()
# slot_num = engine.slot_count

# encrypted = []
# for i in range(n // slot_num + 1):
#     if i != n // slot_num:
#         chunk = data[i*slot_num:(i+1)*slot_num]
#         chunk = (chunk+8.0)/38.0
#         # chunk = chunk/20.0
#     else:
#         chunk = data[i*slot_num:]
#         chunk = (chunk+8.0)/38.0
#         # chunk = chunk/20.0
#     encrypted.append(engine.encrypt(chunk, public_key))

# encrypted_argmax = argmax_multctx(
#     encrypted,
#     slot_num,
#     rotation_key,
#     relinearization_key,
#     conjugation_key,
#     bootstrap_key,
#     engine
# )

# for i in range(len(encrypted_argmax)):
#     decrypted = engine.decrypt(encrypted_argmax[i], secret_key).real
#     decrypted_rounded = [f"{x:.0f}" for x in decrypted[:4]]
#     print(f"chunk first 4 is{i}: {decrypted_rounded}, max is {max(decrypted)}")
#     for j in range(len(decrypted)):
#         if(decrypted[j] > 0.5):
#             print(f"Decrypted argmax chunk {i}: {decrypted[j]}")
#             print(f"Plaintext logit value: {data[i*slot_num + j]}")
# print(f"plaintext max logits value: {max(data)}")


# # data
# # data = [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8]
# # data = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, -0.8]
# data = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
# # data[2] = 0.988  # max at index 2
# n = len(data)
# print(n)
# # encrypt
# encrypted = []
# for i in range(n // (1<<15) + 1):
#     if i != n // (1<<15):
#         chunk = data[i*(1<<15):(i+1)*(1<<15)]
#     else:
#         chunk = data[i*(1<<15):]
#     encrypted.append(engine.encrypt(chunk, secret_key))

# encrypted_argmax = argmax_multctx(
#     encrypted,
#     1<<15,
#     rotation_key,
#     relinearization_key,
#     conjugation_key,
#     bootstrap_key,
#     engine
# )

# # decrypt and print the result
# for i in range(len(encrypted_argmax)):
#     decrypted = engine.decrypt(encrypted_argmax[i], secret_key).real
#     decrypted_rounded = [f"{x:.0f}" for x in decrypted[:8]]
#     print(f"decrypted argmax chunk {i}: {decrypted_rounded}") # if i = 0, should see 0,0,1,0; else see 0,0,0,0


# chunk 0: ['0', '-0', '-0', '-0']
# chunk 1: ['-0', '0', '0', '-0']
# chunk 2: ['-0', '0', '0', '0']
# Decrypted argmax chunk 2: 0.9871332923653212
# Plaintext logit value: -6.558077335357666
# Decrypted argmax chunk 2: 0.9932493508132234
# Plaintext logit value: -7.115799427032471
# chunk 3: ['-0', '0', '-0', '-0']
# Decrypted argmax chunk 3: 0.9844603103920769
# Plaintext logit value: -6.480023384094238
# ✅ Saved draft logits for position 45 to ./test_data/draft_logits_pos_45.csv


# read_f = pd.read_csv("../error_data/error_draft_logits_55.csv", usecols=["logit_value"]).to_numpy()
# read_f_2 = pd.read_csv("../error_data/error_logits_55.csv", usecols=["logit_value"]).to_numpy()
# logits_1 = torch.tensor(read_f, dtype=torch.float32).squeeze()
# logits_2 = torch.tensor(read_f_2, dtype=torch.float32).squeeze()
# # print("New logits_1 shape:", logits_1.shape)

# class ApproximateKLLoss(torch.nn.Module):
#     # KL Divergence loss without the evidence part (log sum exp) 
#     def __init__(self, weight=None, size_average=True):
#         super(ApproximateKLLoss, self).__init__()

#     def forward(self, inputs: Tensor, targets: Tensor) -> Tensor:
#         # temperature = 1.0 / 5.0
#         temperature = 1.0 / 0.6
#         entropy = torch.sum(F.softmax(inputs * temperature) * F.log_softmax(inputs * temperature))  # H
#         # cross entropy part
#         p1j = F.softmax(inputs * temperature)
#         Tz2j = temperature * targets
#         crossentropy = torch.sum(p1j * Tz2j)  # CE
#         evidence_part = Tz2j.max()  # E
#         loss = entropy - crossentropy + evidence_part
#         print("app kl, entropy:", entropy.item(), " crossentropy:", crossentropy.item(), " evidence_part:", evidence_part.item())
#         # print("target logits value top20 is:", torch.topk(targets, 100).values)
#         # loss = loss.sum() / inputs.size(0)
#         return loss

def fhe_KL(engine, draft_probs, entropy, target_logits, relinearization_key, rotation_key, conjugation_key, bootstrap_key, temperature):
    ctx_num = len(target_logits)
    a_max = target_logits[0]
    for i in range(1, ctx_num):
        a_max = fhe_max(a_max, target_logits[i], relinearization_key, engine)
        a_max = engine.bootstrap(
            a_max, relinearization_key, conjugation_key, bootstrap_key
        )
        # decrpted_max = engine.decrypt(a_max, secret_key).real
        # print(f"KL intermediate max after ctx {i} decryption test: {decrpted_max[:16]}")
    a_max = quick_max_N(
        a_max, engine.slot_count, rotation_key, relinearization_key, conjugation_key, bootstrap_key, engine
    )
    # a_max_decrypted = engine.decrypt(a_max, secret_key).real
    # print(f"KL a_max decryption test: {a_max_decrypted[:4]}")
    evidence = engine.add(engine.multiply(a_max, 50.0), -8.0)
    evidence = engine.multiply(evidence, temperature)
    # evidence_decrypted = engine.decrypt(evidence, secret_key).real
    # print(f"KL evidence_decrypted decryption test: {evidence_decrypted[:4]}")

    if len(draft_probs) != len(target_logits):
        raise ValueError("Length of draft_probs and target_logits must be the same.")
    cross_entropy = engine.multiply(draft_probs[0], target_logits[0], relinearization_key)
    for i in range(1, len(draft_probs)):
        cross_entropy = engine.add(cross_entropy, engine.multiply(draft_probs[i], target_logits[i], relinearization_key))
    log2n = int(math.log2(engine.slot_count))
    for i in range(log2n):
        left_rotated = engine.rotate(cross_entropy, rotation_key, -(2**i))
        cross_entropy = engine.add(cross_entropy, left_rotated)
    cross_entropy = engine.add(engine.multiply(cross_entropy, 50.0), -8.0)
    cross_entropy = engine.multiply(cross_entropy, temperature)
    kl_divergence = engine.add(engine.multiply(cross_entropy, -1.0), entropy)
    kl_divergence = engine.add(kl_divergence, evidence)
    return kl_divergence, entropy, cross_entropy

# approx_kl = ApproximateKLLoss()
# approx_loss = approx_kl(logits_1, logits_2)
# print("Approximate KL Loss:", approx_loss.item())

# # temperature = 1.0 / 5.0
# temperature = 1.0 / 0.6
# p_teacher = F.softmax(logits_1 * temperature)
# p_student = F.softmax(logits_2 * temperature)
# # true_kl = torch.sum(p_teacher * (torch.log(p_teacher) - torch.log(p_student)))
# true_kl = F.kl_div(torch.log(p_student), p_teacher, reduction='none').sum(dim=-1)
# print("True KL Divergence:", true_kl.item())

# # ===== Step 4: Compare =====
# print("\n--- KL Comparison ---")
# print(f"Approximate KL: {approx_loss.item():.6f}")
# print(f"True KL:        {true_kl.item():.6f}")
# print(f"Difference:     {(approx_loss - true_kl).item():.6f}")


# engine = Engine(use_bootstrap=True, mode="gpu")
# secret_key = engine.create_secret_key()
# public_key = engine.create_public_key(secret_key)
# rotation_key = engine.create_rotation_key(secret_key)
# relinearization_key = engine.create_relinearization_key(secret_key)
# conjugation_key = engine.create_conjugation_key(secret_key)
# bootstrap_key = engine.create_bootstrap_key(secret_key, stage_count=3)

# n = len(read_f)
# entropy = torch.sum(p_teacher * torch.log(p_teacher)).item()
# draft_probs = p_teacher.detach().cpu().numpy()
# target_logits_origin = logits_2.detach().cpu().numpy()
# target_logits = target_logits_origin * temperature

# # print("original target logits max is :", np.max(target_logits_origin))
# # print("* temperature scaled target logits max is :", np.max(target_logits))
# encrypted_draft_probs = []
# encrypted_target_logits = []
# for i in range(n // engine.slot_count + 1):
#     if i != n // (1<<15):
#         chunk = draft_probs[i*(1<<15):(i+1)*(1<<15)]
#         chunk2 = target_logits[i*(1<<15):(i+1)*(1<<15)]
#     else:
#         chunk = draft_probs[i*(1<<15):]
#         chunk2 = target_logits[i*(1<<15):]
#         chunk3 = target_logits_origin[i*(1<<15):]
#     encrypted_draft_probs.append(engine.encrypt(chunk, public_key))
#     encrypted_target_logits.append(engine.encrypt((chunk2/temperature + 8.0)/50.0, public_key))

# # encrypted_kl, entropy, cross_entropy = fhe_KL(
# #     engine,
# #     encrypted_draft_probs,
# #     entropy,
# #     encrypted_target_logits,
# #     relinearization_key,
# #     rotation_key,
# #     conjugation_key,
# #     bootstrap_key,
# #     temperature
# # )
# # decrypted_kl = engine.decrypt(encrypted_kl, secret_key).real
# # print("FHE KL Divergence:", decrypted_kl[0])

# # decrypted_ce = engine.decrypt(cross_entropy, secret_key).real
# # print("FHE Cross Entropy:", decrypted_ce[0])

# # print(" Entropy:", entropy)


# # test: 取出logits * temperature最大值 evidence
# test_max_logits = encrypted_target_logits
# ctx_num = len(test_max_logits)
# a_max = test_max_logits[0]
# for i in range(1, ctx_num):
#     a_max = fhe_max(a_max, test_max_logits[i], relinearization_key, engine)
#     a_max = engine.bootstrap(
#         a_max, relinearization_key, conjugation_key, bootstrap_key
#     )
#     # decrpted_max = engine.decrypt(a_max, secret_key).real
#     # print(f"KL intermediate max after ctx {i} decryption test: {decrpted_max[:16]}")
# a_max = quick_max_N(
#     a_max, engine.slot_count, rotation_key, relinearization_key, conjugation_key, bootstrap_key, engine
# )
# a_max_decrypted = engine.decrypt(a_max, secret_key).real
# print(f"KL a_max decryption test: {a_max_decrypted[:4]}")
# evidence = engine.add(engine.multiply(a_max, 38.0), -8.0)
# evidence = engine.multiply(evidence, temperature)
# evidence_decrypted = engine.decrypt(evidence, secret_key).real
# print(f"KL evidence_decrypted decryption test: {evidence_decrypted[:4]}")
