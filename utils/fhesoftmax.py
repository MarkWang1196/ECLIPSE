import numpy as np
import pandas as pd
import math
from desilofhe import Engine


def he_inv(engine, numerator, denominator, epsilon, alpha, relinearization_key, conjugation_key, bootstrap_key, delta = 1):
    d = 0
    an = Ciphertext(numerator, delta)
    bn = Ciphertext(denominator, delta)
    en = epsilon
    while en<1-alpha:

        if an.level > engine.max_level - 3:
            scale_adjust=int(1/(bn.delta*4)/2)
            if scale_adjust>1:
                #Denoise imaginary part
                conj_an=Ciphertext(engine.conjugate(an.ciphertext, conjugation_key), an.delta)
                an=Ciphertext(engine.add(an.ciphertext,conj_an.ciphertext), an.delta*2)
                conj_bn=Ciphertext(engine.conjugate(bn.ciphertext, conjugation_key),bn.delta)
                bn=Ciphertext(engine.add(bn.ciphertext,conj_bn.ciphertext), bn.delta*2)
                scale_adjust=int(1/(bn.delta*4)/2)
            else:
                scale_adjust=1
            bn = Ciphertext(engine.multiply(bn.ciphertext, scale_adjust), bn.delta*scale_adjust)
            an = Ciphertext(engine.multiply(an.ciphertext, 1), an.delta*scale_adjust)
            temp = engine.add(an.ciphertext, engine.multiply_imaginary_integer(bn.ciphertext, 1))

            temp1 = engine.bootstrap(engine.multiply(temp, 2**4), relinearization_key, conjugation_key, bootstrap_key)
            temp1 = engine.multiply(temp1, 1/2**4/1.2)
            conj = engine.conjugate(temp1, conjugation_key)
            an.ciphertext = engine.add(temp1, conj)
            bn.ciphertext = engine.multiply_imaginary_integer(engine.sub(conj, temp1), 1)
        
        d = d+1
        kn=2/(en+1)
        an_temp = Ciphertext(engine.multiply(engine.add(bn.ciphertext, -2/kn*bn.delta), -1), bn.delta)
        an = Ciphertext(engine.multiply(an.ciphertext,an_temp.ciphertext), an.delta*an_temp.delta)
        an = Ciphertext(an.ciphertext, an.delta/kn**2)

        bn_temp = Ciphertext(engine.multiply(engine.add(bn.ciphertext,-2/kn*bn.delta), -1), bn.delta)
        bn = Ciphertext(engine.multiply(bn.ciphertext,bn_temp.ciphertext), bn.delta*bn_temp.delta)
        bn = Ciphertext(bn.ciphertext, bn.delta/kn**2)
        en=kn*en*(2-kn*en)

        scale_adjust=int(1/bn.delta/2**8)
        if scale_adjust>1:
            conj_an=Ciphertext(engine.conjugate(an.ciphertext, conjugation_key), an.delta)
            an=Ciphertext(engine.add(an.ciphertext,conj_an.ciphertext), an.delta*2)
            conj_bn=Ciphertext(engine.conjugate(bn.ciphertext, conjugation_key),bn.delta)
            bn=Ciphertext(engine.add(bn.ciphertext,conj_bn.ciphertext), bn.delta*2)
            scale_adjust=int(1/bn.delta/2**8)
        else:
            scale_adjust=1
        
        bn = Ciphertext(engine.multiply(bn.ciphertext, scale_adjust), bn.delta*scale_adjust)
        an = Ciphertext(engine.multiply(an.ciphertext, scale_adjust), an.delta*scale_adjust)
        
    output_precision = en
    return an.ciphertext, an.delta, output_precision

def he_exp1(engine, enc_x, relinearization_key, n=2):

    enc_x = engine.multiply(enc_x, 1.0/n)
    p = [1.0] * 16
    p = np.array(p)

    exp_x = evaluate_polynomial_stockmeyer(engine, p, enc_x, relinearization_key)
    # exp_x = engine.add(enc_x, 1.0)
    for _ in range(int(np.log2(n))):
        exp_x = engine.multiply(exp_x, exp_x, relinearization_key)
    return exp_x

def he_inverse(engine, enc_x, relinearization_key, iter=4):
    y = engine.multiply(engine.add(enc_x, -1.0), -1.0)
    temp = engine.add(y, 1.0)
    result = temp
    for _ in range(iter):
        y = engine.multiply(y, y, relinearization_key)
        temp = engine.add(y, 1.0)
        result = engine.multiply(result, temp, relinearization_key)
    return result

def inverse(x, iter=4):
    y = -x + 1.0
    temp = y + 1.0
    result = temp
    for _ in range(iter):
        y = y * y
        temp = y + 1.0
        result = result * temp
    return result

def evaluate_polynomial_stockmeyer(engine, p:np.array, x, relinearization_key):
    degree = len(p) - 1

    # 1. Baby steps: X2, X3 
    x2 = engine.multiply(x, x, relinearization_key)
    x3 = engine.multiply(x, x2, relinearization_key)
    x_powers = [None, x, x2, x3]

    def evaluate_baby_poly(coeffs:np.array):
        if len(coeffs) == 1:
            return coeffs[0]
        else:
            result = engine.multiply(x_powers[1], coeffs[1])
            if len(coeffs) == 2:
                return engine.add(result, coeffs[0])
            elif len(coeffs) == 3:
                result = engine.add(result, engine.multiply(x_powers[2], coeffs[2]))
                return engine.add(result, coeffs[0])
            else:
                result = engine.add(result, engine.multiply(x_powers[2], coeffs[2]))
                ax3 = engine.multiply(x_powers[2], engine.multiply(x, coeffs[3]), relinearization_key)
                result = engine.add(result, ax3)
                return engine.add(result, coeffs[0])
    # 2. Giant steps: X4, X8, X16
    x4 = engine.multiply(x2, x2, relinearization_key)
    x8 = engine.multiply(x4, x4, relinearization_key)
    
    if degree >=16:
        x16 = engine.multiply(x8, x8, relinearization_key)  # x^16

    #3. Stockmeyer's Algorithm
    if len(p) > 16:
        subpolys = np.split(p, len(p)//4)
        baby_results = [evaluate_baby_poly(subpoly) for subpoly in subpolys]
        gs1 = []
        for i in range(0, len(baby_results), 2):
            if i + 1 < len(baby_results):
                gs1.append(engine.add(baby_results[i], engine.multiply(baby_results[i+1], x4, relinearization_key)))
            else:
                gs1.append(baby_results[i])
        gs2 = []
        for i in range(0, len(gs1), 2):
            if i + 1 < len(gs1):
                gs2.append(engine.add(gs1[i], engine.multiply(gs1[i+1], x8, relinearization_key)))
            else:
                gs2.append(gs1[i])
        result = engine.add(gs2[0], engine.multiply(gs2[1], x16, relinearization_key))
    elif len(p) == 16:
        subpolys = np.split(p, 4)
        baby_results = [evaluate_baby_poly(subpoly) for subpoly in subpolys]
        gs1 = []
        for i in range(0, 4, 2):
            gs1.append(engine.add(baby_results[i], engine.multiply(baby_results[i+1], x4, relinearization_key)))
        result = engine.add(gs1[0], engine.multiply(gs1[1], x8, relinearization_key))
        
    return result

def he_softmax(engine, enc_x, vacub_size, relinearization_key, rotation_key, n = 2**8):
    slot_num = engine.slot_count
    slide = len(enc_x)
    for i in range(slide):
        enc_x[i] = he_exp1(engine, enc_x[i], relinearization_key, n=n)
    mask = [1.0]*(vacub_size%slot_num) + [0.0]*(slot_num - vacub_size%slot_num)
    enc_x[-1] = engine.multiply(enc_x[-1], mask)

    # print(f"enc_x polynomail: {enc_x[0].polynomial_count}")

    enc_sum = enc_x[0]
    for i in range(1, slide):
        enc_sum = engine.add(enc_sum, enc_x[i])
    for i in range(int(math.log2(slot_num))):
        rotated = engine.rotate(enc_sum, rotation_key, -(2**i))
        enc_sum = engine.add(enc_sum, rotated)
    enc_sum = engine.multiply(enc_sum, 1.0/(vacub_size*np.e))

    # print(f"enc_sum polynomail: {enc_sum.polynomial_count}")

    exp_inv = he_inverse(engine, enc_sum, relinearization_key)

    # print(f"exp_inv polynomail: {exp_inv.polynomial_count}")

    exp_inv = engine.multiply(exp_inv, 1.0/(vacub_size*np.e))

    # print(f"exp_inv polynomail: {exp_inv.polynomial_count}")

    for i in range(slide):
        enc_x[i] = engine.multiply(enc_x[i], exp_inv, relinearization_key)

    # print(f"enc_x polynomail: {enc_x[0].polynomial_count}")
    return enc_x


def he_exp2(engine, enc_x, relinearization_key, conjugation_key, bootstrap_key, n=2):

    enc_x = engine.multiply(enc_x, 1.0/n)
    p = [1.0] * 16
    p = np.array(p)

    exp_x = evaluate_polynomial_stockmeyer(engine, p, enc_x, relinearization_key) # cost 5 levels
    for _ in range(int(np.log2(n))):
        if exp_x.level < 2:
            exp_x = engine.bootstrap(exp_x, relinearization_key, conjugation_key, bootstrap_key)
        exp_x = engine.multiply(exp_x, exp_x, relinearization_key)
    return exp_x

def he_softmax_N(engine, enc_x, vacub_size, relinearization_key, conjugation_key, bootstrap_key, rotation_key, secret_key, n = 2**8):
    slot_num = engine.slot_count
    slide = len(enc_x)
    for i in range(slide):
        enc_x[i] = he_exp2(engine, enc_x[i], relinearization_key, conjugation_key, bootstrap_key, n=n)
    mask = [1.0]*(vacub_size%slot_num) + [0.0]*(slot_num - vacub_size%slot_num)
    enc_x[-1] = engine.multiply(enc_x[-1], mask) # enc_x[3] level = 2

    enc_sum = enc_x[0]
    for i in range(1, slide):
        enc_sum = engine.add(enc_sum, enc_x[i])
    for i in range(int(math.log2(slot_num))):
        rotated = engine.rotate(enc_sum, rotation_key, -(2**i))
        enc_sum = engine.add(enc_sum, rotated)

    enc_sum = engine.multiply(enc_sum, 1.0/6.0)
    enc_sum = engine.bootstrap(enc_sum, relinearization_key, conjugation_key, bootstrap_key)

    exp_inv = he_inverse(engine, enc_sum, relinearization_key)  # he_inverse cost 6 levels

    exp_inv = engine.multiply(exp_inv, 1.0/6.0)

    for i in range(slide):
        enc_x[i] = engine.multiply(enc_x[i], exp_inv, relinearization_key)

    return enc_x


class Ciphertext:
    def __init__(self, ciphertext, delta):
        self.ciphertext = ciphertext
        self.delta = delta

# engine = Engine(use_bootstrap=True, mode="gpu")
# secret_key = engine.create_secret_key()
# public_key = engine.create_public_key(secret_key)
# rotation_key = engine.create_rotation_key(secret_key)
# relinearization_key = engine.create_relinearization_key(secret_key)
# conjugation_key = engine.create_conjugation_key(secret_key)
# bootstrap_key = engine.create_bootstrap_key(secret_key, stage_count=3)

# read_f = pd.read_csv("../error_data/error_logits_60.csv", usecols=["logit_value"]).to_numpy()
# n = len(read_f)
# data = read_f.flatten()
# slot_num = engine.slot_count

# encrypted = []
# for i in range(n // slot_num + 1):
#     if i != n // slot_num:
#         chunk = data[i*slot_num:(i+1)*slot_num]
#         # chunk = (chunk+8.0)/38.0
#         # chunk = chunk/20.0
#     else:
#         chunk = data[i*slot_num:]
#         # chunk = (chunk+8.0)/38.0
#         # chunk = chunk/20.0
#     encrypted.append(engine.encrypt(chunk, public_key))

# stfmx_x = he_softmax(engine, encrypted, n, relinearization_key, rotation_key, n=2**8)
# print("the level of softmax is", stfmx_x[0].level)
# decrypted_sftmx = []
# for i in range(len(stfmx_x)):
#     decrypted_sftmx.append(engine.decrypt(stfmx_x[i], secret_key).real)
# print("softmax value is", max([x.max() for x in decrypted_sftmx]))

# should_be_sftmax = np.exp(data*1.0/n)/np.sum(np.exp(data*1.0/n))
# print("plaintext sftmax value is", should_be_sftmax.max())


# scale_n = 2**8
# exptest = he_exp1(engine, encrypted[0], relinearization_key, n=scale_n)
# print("the level of he_exp is", exptest.level)
# exptest = engine.bootstrap(exptest, relinearization_key, conjugation_key, bootstrap_key)
# print("the level after bts is", exptest.level)
# invtest = he_inverse(engine, exptest, relinearization_key, iter=4)
# plain_exp_test = np.exp(data)
# print("plain exp test:", plain_exp_test[:16])
# decrypted_exp = engine.decrypt(exptest, secret_key).real[:16]
# print("he exp test decrypted:", decrypted_exp)

# plain_sftm_test = softmax(data)
# print("plain softmax test:", plain_sftm_test[:16])
# sftm_test = he_softmax(engine, encrypted, n, relinearization_key, rotation_key, scale_n)
# decrypted_sftm = engine.decrypt(sftm_test[0], secret_key).real[:16]
# print("he softmax test decrypted:", decrypted_sftm)

# for _ in range(int(np.log2(scale_n))):
#         invtest = engine.multiply(invtest, invtest, relinearization_key)

# print("the level of he_inv is", invtest.level)
# # print("he exp test decrypted:", engine.decrypt(exptest, secret_key).real[:10])
# print("he inv test decrypted:", engine.decrypt(invtest, secret_key).real[:10])

# test_Data = data[:10]
# # print("exp should be:", np.exp(test_Data))
# print("inv should be:", 1.0/np.exp(test_Data))