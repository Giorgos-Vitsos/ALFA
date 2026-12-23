import math

def hit(found,relevant,k)->bool:
    for id in found[:k]:
        if id in relevant:
            return True
    return False

def reciprocal_rank(found,relevant,k)->float:
    for i,id in enumerate(found[:k],start=1):
        if id in relevant:
            return 1/i
    return 0

def ndcg(found,relevant,k)->float:
    relevant_sum=0
    best_case=0
    for i,id in enumerate(found[:k],start=1):
            if id in relevant:
                relevant_sum+=1/math.log2(i+1)
    for i in range(1,min(len(relevant),k)+1):
        best_case+=1/math.log2(i+1)
    return relevant_sum/best_case