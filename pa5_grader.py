# Sample autograder for PA5
# =========================
#
# Place in same directory as attention_mechanism.py files to run
#
import numpy as np
import time
from datetime import datetime
import os
import torch
import torch, torchtext, sys
print(f"[env check] python {sys.version.split()[0]}, torch {torch.__version__}, torchtext {torchtext.__version__}")

# Track sumbission score
score = 0
max_score = 70

# Prompt for manual input
def points(prompt='Points? (0-10): '):
    while "the answer is invalid":
        pts = int(input(prompt).lower().strip())
        if pts >= 0 and pts <= 10:
            return pts

def print_score():
   print(f'Score: {score}/{max_score}\n')

print('1. Importing AttentionMechanism from student solution...\n')

# import from student solution
from attention_mechanism import AttentionMechanism
attn = AttentionMechanism()
print("PASSED")
score += 3

print('2. Checking cosine similarity implemention...\n')

a = torch.tensor([1,0,1])
b = torch.tensor([0,1,1])
sim = attn.cosine_sim(a,b)
if np.allclose(sim,0.5):
    print("PASSED")
    score += 5
else:
    print("FAILED")
    print(f"Correct: 0.5")
    print(f"Output: {sim}")
    
print('3. Checking where_is implemention...\n')

sentence_dict = {0 : "President Joseph R. Biden, Jr. met virtually on November 15 with President Xi Jinping of the                      People’s Republic of China (PRC).".split(),
                 1 : "The two leaders discussed the complex nature of relations between our two countries and the importance of managing competition responsibly.".split()
                }
found  = attn.where_is("President",sentence_dict)
corr1 = {0: [0, 11], 1: []}
corr2 = {0: [0, 11]}
if found == corr1 or found == corr2:
    print("PASSED")
    score += 5
else:
    print("FAILED")
    print(f"Correct: {corr}")
    print(f"Output: {found}")

print('4. Checking apply_attention implemention...\n')

# import from student solution
from multihead_attention_layer import MultiHeadAttentionLayer
attn_heads = MultiHeadAttentionLayer(4, 2, 0.0,\
    torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

Q = torch.tensor([[[[0,1,2], [3,4,5], [6,7,8], [9,10,11]]]],dtype=torch.float)
K = torch.tensor([[[[3,12,45], [59,2,5], [1,43,5], [4,3,45.3]]]],dtype=torch.float)
V = torch.tensor([[[[5,1,20], [56,0,5], [.16,3,2], [-1,1,23.7]]]],dtype=torch.float)

x, attention = attn_heads.apply_attention(Q,K,V)
    
x = x.squeeze(0).squeeze(0).detach()
attention = attention.squeeze(0).squeeze(0).detach()

corr_x = np.array([[ 4.9842,  1.0000, 20.0097],
                    [ 5.0000,  1.0000, 20.0000],
                    [ 5.0000,  1.0000, 20.0000],
                    [ 5.0000,  1.0000, 20.0000]])
                    
corr_attention = np.array([[9.9737e-01, 2.2936e-28, 8.9397e-16, 2.6259e-03],
                            [1.0000e+00, 7.7506e-23, 6.5828e-26, 2.1212e-10],
                            [1.0000e+00, 2.6121e-17, 4.8345e-36, 1.7090e-17],
                            [1.0000e+00, 8.8038e-12, 0.0000e+00, 1.3769e-24]])
                            
if np.allclose(x,corr_x) and np.allclose(attention,corr_attention):
    print("PASSED")
    score += 35
else:
    print("FAILED")
    print(f"Correct x: {corr_x}")
    print(f"Output x: {x}")
    print(f"Correct attention: {corr_attention}")
    print(f"Output attention: {attention}")
    
print('5. Manual check of check_embeddings_val (should include at least 10 words)...\n')

pts = points()
print(f'\n{pts}/10')
score += pts
    
print('6. Manual check of check_embeddings_test (should include at least 10 words)...\n')

pts = points()
print(f'\n{pts}/10')
score += pts
           
print_score()
