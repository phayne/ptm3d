/**
 * @file vf_tool_ply_reader.h
 * @brief Binary PLY readers shared by the hand-run tools illum_check,
 *        vf_examine_pairs, vf_hemisphere_mc and vf_mc_flux.
 *
 * Two readers, which differ in two places. readPLY reads vertex normals when
 * the vertex element has an nx property and sizes int16/uint16 properties as
 * 4 bytes (psz); readPLYAllNormals reads normals only when nx, ny and nz are
 * all present and sizes int16/uint16 as 2 bytes (plySize). Each tool uses one
 * of them, so both are marked [[maybe_unused]].
 */
#ifndef PTM_VF_TOOL_PLY_READER_H
#define PTM_VF_TOOL_PLY_READER_H

#include <array>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// Size in bytes of a PLY scalar type (4 for any type not listed)
[[maybe_unused]] static int psz(const std::string&t){ if(t=="double"||t=="float64")return 8; if(t=="char"||t=="uchar"||t=="int8"||t=="uint8")return 1; if(t=="short"||t=="ushort")return 2; return 4; }
// Read vertices, optional vertex normals and faces from a binary
// little-endian PLY. Only the first three indices of each face are kept.
[[maybe_unused]] static bool readPLY(const std::string&p,std::vector<std::array<double,3>>&V,std::vector<std::array<int,3>>&F,std::vector<std::array<double,3>>&N){
    std::ifstream f(p,std::ios::binary); if(!f)return false; std::string ln; size_t nv=0,nf=0; bool iv=false;
    std::vector<std::pair<std::string,std::string>> vp;
    while(std::getline(f,ln)){ if(!ln.empty()&&ln.back()=='\r')ln.pop_back(); std::istringstream is(ln); std::string t; is>>t;
        if(t=="element"){std::string w;size_t n;is>>w>>n; if(w=="vertex"){nv=n;iv=true;}else iv=false; if(w=="face")nf=n;}
        else if(t=="property"){if(iv){std::string a,b;is>>a>>b;vp.push_back({a,b});}} else if(t=="end_header")break; }
    if(!nv||!nf)return false; int o[3]={-1,-1,-1},no[3]={-1,-1,-1}; std::string ty[3],nty[3]; int st=0;
    for(auto&q:vp){ if(q.second=="x"){o[0]=st;ty[0]=q.first;}else if(q.second=="y"){o[1]=st;ty[1]=q.first;}
        else if(q.second=="z"){o[2]=st;ty[2]=q.first;}else if(q.second=="nx"){no[0]=st;nty[0]=q.first;}
        else if(q.second=="ny"){no[1]=st;nty[1]=q.first;}else if(q.second=="nz"){no[2]=st;nty[2]=q.first;} st+=psz(q.first); }
    bool hv=no[0]>=0; V.resize(nv);N.assign(nv,{{0,0,0}}); std::vector<char> r(st);
    auto rd=[&](int off,const std::string&t){ if(t=="double"||t=="float64"){double d;std::memcpy(&d,r.data()+off,8);return d;} float fl;std::memcpy(&fl,r.data()+off,4);return (double)fl; };
    for(size_t i=0;i<nv;++i){f.read(r.data(),st); for(int k=0;k<3;++k)V[i][k]=rd(o[k],ty[k]); if(hv)for(int k=0;k<3;++k)N[i][k]=rd(no[k],nty[k]); }
    F.resize(nf); for(size_t i=0;i<nf;++i){unsigned char c;f.read((char*)&c,1);std::vector<int> id(c);f.read((char*)id.data(),c*4);F[i]={id[0],id[1],id[2]};}
    return true;
}

// Size in bytes of a PLY scalar type (4 for any type not listed)
[[maybe_unused]] static int plySize(const std::string&t){
    if(t=="float"||t=="float32"||t=="int"||t=="int32"||t=="uint"||t=="uint32")return 4;
    if(t=="double"||t=="float64")return 8; if(t=="char"||t=="uchar"||t=="int8"||t=="uint8")return 1;
    if(t=="short"||t=="ushort"||t=="int16"||t=="uint16")return 2; return 4; }
// Read vertices, optional vertex normals and faces from a binary
// little-endian PLY. Only the first three indices of each face are kept.
[[maybe_unused]] static bool readPLYAllNormals(const std::string&path,std::vector<std::array<double,3>>&verts,std::vector<std::array<int,3>>&faces,std::vector<std::array<double,3>>&vn){
    std::ifstream f(path,std::ios::binary); if(!f)return false;
    std::string line; size_t nv=0,nf=0; bool inV=false; std::vector<std::pair<std::string,std::string>> vp;
    while(std::getline(f,line)){ if(!line.empty()&&line.back()=='\r')line.pop_back();
        std::istringstream is(line); std::string t; is>>t;
        if(t=="element"){std::string w;size_t n;is>>w>>n; if(w=="vertex"){nv=n;inV=true;}else{inV=false;} if(w=="face")nf=n;}
        else if(t=="property"){if(inV){std::string ty,nm;is>>ty>>nm;vp.push_back({ty,nm});}}
        else if(t=="end_header")break; }
    if(nv==0||nf==0)return false;
    int off[3]={-1,-1,-1},nof[3]={-1,-1,-1}; std::string ty[3],nty[3]; int stride=0;
    for(auto&p:vp){ if(p.second=="x"){off[0]=stride;ty[0]=p.first;} else if(p.second=="y"){off[1]=stride;ty[1]=p.first;}
        else if(p.second=="z"){off[2]=stride;ty[2]=p.first;} else if(p.second=="nx"){nof[0]=stride;nty[0]=p.first;}
        else if(p.second=="ny"){nof[1]=stride;nty[1]=p.first;} else if(p.second=="nz"){nof[2]=stride;nty[2]=p.first;}
        stride+=plySize(p.first); }
    bool hv=(nof[0]>=0&&nof[1]>=0&&nof[2]>=0);
    verts.resize(nv); vn.assign(nv,{{0,0,0}}); std::vector<char> row(stride);
    auto rd=[&](int o,const std::string&t)->double{ if(t=="double"||t=="float64"){double d;std::memcpy(&d,row.data()+o,8);return d;} float fl;std::memcpy(&fl,row.data()+o,4);return fl; };
    for(size_t i=0;i<nv;++i){ f.read(row.data(),stride); for(int k=0;k<3;++k)verts[i][k]=rd(off[k],ty[k]); if(hv)for(int k=0;k<3;++k)vn[i][k]=rd(nof[k],nty[k]); }
    faces.resize(nf);
    for(size_t i=0;i<nf;++i){ unsigned char c; f.read((char*)&c,1); std::vector<int> idx(c); f.read((char*)idx.data(),c*sizeof(int)); faces[i]={idx[0],idx[1],idx[2]}; }
    return true;
}

#endif  // PTM_VF_TOOL_PLY_READER_H
