#include <string>
#include <cstdio>
#include <cstdlib>
// Bolt's last block reuses KV. Save signals immediately surrounding the
// down projection, and the last block's remaining per-layer embedding.
static std::vector<float> vals[4];
static bool inspect_node(ggml_tensor *t,bool ask,void*){
 std::string n=t->name;
 int slot=n=="attn_out-34"?0:n=="ffn_geglu-34"?1:n=="ffn_out-34"?2:
     (t->op==GGML_OP_MUL && t->ne[0]==256 && t->src[1]->op==GGML_OP_GET_ROWS)?3:-1;
 if(ask)return slot>=0;
 if(slot<0)return true;
 if(slot==3)t=t->src[1];
 if(t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t))return false;
 vals[slot].resize(ggml_nelements(t));
 ggml_backend_tensor_get(t,vals[slot].data(),0,ggml_nbytes(t));
 return true;
}
extern "C" int copy_features(int idx,int length,float* dest){
 if(idx<0||idx>3)return -1;
 if(length!=(int)vals[idx].size())return -(int)vals[idx].size()-1;
 std::copy(vals[idx].begin(),vals[idx].end(),dest);vals[idx].clear();return 0;
}
