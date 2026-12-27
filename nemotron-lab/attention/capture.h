#include <string>
#include <cstdio>
#include <cstdlib>
// The last Gemma4 block reuses KV. Only requested output rows enter this block.
static std::vector<float> vals[3];
static bool inspect_node(ggml_tensor *t,bool ask,void*){
 std::string n=t->name;
 int slot=n=="l_out-33"?0:n=="kqv_out-34"?1:
     (t->op==GGML_OP_MUL && t->ne[0]==256 && t->src[1]->op==GGML_OP_GET_ROWS)?2:-1;
 if(ask)return slot>=0;
 if(slot<0)return true;
 if(slot==2)t=t->src[1];
 if(t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t))return false;
 vals[slot].resize(ggml_nelements(t));
 ggml_backend_tensor_get(t,vals[slot].data(),0,ggml_nbytes(t));
 return true;
}
extern "C" int copy_features(int idx,int length,float* dest){
 if(idx<0||idx>2||length!=(int)vals[idx].size())return -1;
 std::copy(vals[idx].begin(),vals[idx].end(),dest);vals[idx].clear();return 0;
}
