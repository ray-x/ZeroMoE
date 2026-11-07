// Round-trip check of the EXPERT_STEP / EXPERT_RESULT codec. Build: g++ -std=c++23 -Inet tests/test_cluster_expert_wire.cpp net/cluster_protocol.cpp
#include "cluster_protocol.hpp"
#include <cassert>
#include <cstdio>
using namespace zeromoe::net;
int main(){
  int ids[3]={5,9,300}; float w[3]={.5f,.25f,.125f}; float in[4]={1,-2,3.5f,0};
  std::vector<std::uint8_t> b(expert_step_size(4,3));
  assert(encode_expert_step_into(b.data(),b.size(),7,4,3,ids,w,in)==b.size());
  assert(encode_expert_step_into(b.data(),b.size()-1,7,4,3,ids,w,in)==0);
  ExpertStepView v; assert(decode_expert_step(b.data(),b.size(),v)==Status::Ok);
  assert(v.layer==7&&v.id(2)==300&&v.weight(1)==.25f&&v.in(2)==3.5f);
  assert(decode_expert_step(b.data(),b.size()-1,v)!=Status::Ok);
  float s[2]={1.5f,-4}; std::vector<std::uint8_t> r(expert_result_size(2));
  encode_expert_result_into(r.data(),r.size(),7,2,42,s);
  ExpertResultView rv; assert(decode_expert_result(r.data(),r.size(),rv)==Status::Ok);
  assert(rv.us_compute==42&&rv.value(1)==-4);
  assert(msg_type_valid(15)&&!msg_type_valid(16));
  puts("expert wire ok");
}
