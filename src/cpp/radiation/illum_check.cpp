/**
 * @file illum_check.cpp
 * @brief Command-line tool: fraction of Sun-facing faces that are lit, with
 *        shadow rays started at a chosen height above each face.
 *
 * A face faces the Sun if cos(incidence) = n . s > graze_cos, with s the unit
 * vector toward (sx, sy, sz) from the origin. Its shadow ray starts lift_m
 * along the facet normal from the centroid and runs toward the Sun. Repeating
 * the run with several lifts separates real shadows, whose lit fraction does
 * not change with the lift, from self-shadowing by sub-facet roughness of the
 * mesh, which goes away as the origin rises.
 *
 * An optional occluder mesh (for example a coarse ring of distant terrain) is
 * added to the scene but not tested. The scene is recentered on the bounding
 * box of both meshes, as in illumination_model.cpp. Facet normals are the
 * mean of the PLY vertex normals (nx, ny, nz), which the mesh must carry.
 * If ILLUM_OUT is set, one byte per face (1 lit, 0 otherwise) is written to
 * that path.
 *
 * Usage: illum_check <mesh.ply> <sx> <sy> <sz> [lift_m=2] [graze_cos=0.07] [occluder.ply]
 */
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <array>
#include <string>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <embree4/rtcore.h>
#include "vf_tool_ply_reader.h"

using V3 = std::array<double,3>;
static double dot(const V3&a,const V3&b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static V3 nrm(const V3&a){double L=std::sqrt(dot(a,a));return L>0?V3{{a[0]/L,a[1]/L,a[2]/L}}:a;}
int main(int argc,char**argv){
    if(argc<5){std::cerr<<"usage: illum_check <mesh.ply> <sx> <sy> <sz> [lift_m=2] [graze_cos=0.07]\n";return 2;}
    V3 sun=nrm({{std::atof(argv[2]),std::atof(argv[3]),std::atof(argv[4])}});
    double lift=argc>5?std::atof(argv[5]):2.0;
    double gc =argc>6?std::atof(argv[6]):0.07;
    std::vector<V3> V,N; std::vector<std::array<int,3>> F;
    if(!readPLY(argv[1],V,F,N)){std::cerr<<"load fail\n";return 1;}
    size_t nf=F.size(); std::vector<V3> ctr(nf),fn(nf);
    for(size_t i=0;i<nf;++i){const V3&a=V[F[i][0]],&b=V[F[i][1]],&c=V[F[i][2]];
        ctr[i]={{(a[0]+b[0]+c[0])/3,(a[1]+b[1]+c[1])/3,(a[2]+b[2]+c[2])/3}};
        fn[i]=nrm({{N[F[i][0]][0]+N[F[i][1]][0]+N[F[i][2]][0],N[F[i][0]][1]+N[F[i][1]][1]+N[F[i][2]][1],N[F[i][0]][2]+N[F[i][1]][2]+N[F[i][2]][2]}}); }
    // Optional occluder mesh, added to the scene to block rays only
    std::vector<V3> Vo,No; std::vector<std::array<int,3>> Fo;
    bool have_occ = (argc>7);
    if(have_occ){ if(!readPLY(argv[7],Vo,Fo,No)){std::cerr<<"occluder load fail\n";return 1;} }

    // Recenter on the bounding-box center of both meshes, as illumination_model.cpp
    // does, to limit float32 round-off in the scene coordinates
    V3 bbmin=V[0],bbmax=V[0];
    auto upd=[&](const std::vector<V3>&P){ for(auto&v:P)for(int k=0;k<3;++k){bbmin[k]=std::min(bbmin[k],v[k]);bbmax[k]=std::max(bbmax[k],v[k]);} };
    upd(V); if(have_occ) upd(Vo);
    V3 sh={{0.5*(bbmin[0]+bbmax[0]),0.5*(bbmin[1]+bbmax[1]),0.5*(bbmin[2]+bbmax[2])}};
    RTCDevice dev=rtcNewDevice(nullptr); RTCScene sc=rtcNewScene(dev);
    auto addgeo=[&](const std::vector<V3>&P,const std::vector<std::array<int,3>>&FF){
        RTCGeometry g=rtcNewGeometry(dev,RTC_GEOMETRY_TYPE_TRIANGLE);
        float* vb=(float*)rtcSetNewGeometryBuffer(g,RTC_BUFFER_TYPE_VERTEX,0,RTC_FORMAT_FLOAT3,12,P.size());
        for(size_t i=0;i<P.size();++i){vb[3*i]=float(P[i][0]-sh[0]);vb[3*i+1]=float(P[i][1]-sh[1]);vb[3*i+2]=float(P[i][2]-sh[2]);}
        unsigned* ib=(unsigned*)rtcSetNewGeometryBuffer(g,RTC_BUFFER_TYPE_INDEX,0,RTC_FORMAT_UINT3,12,FF.size());
        for(size_t i=0;i<FF.size();++i){ib[3*i]=FF[i][0];ib[3*i+1]=FF[i][1];ib[3*i+2]=FF[i][2];}
        rtcCommitGeometry(g);rtcAttachGeometry(sc,g);rtcReleaseGeometry(g);
    };
    addgeo(V,F); if(have_occ) addgeo(Vo,Fo);
    rtcCommitScene(sc);
    if(have_occ) std::cerr<<"  (occluder "<<argv[7]<<": "<<Fo.size()<<" faces added)\n";

    long facing=0, lit=0;
    std::vector<char> litflag(nf,0);
    RTCOccludedArguments oa; rtcInitOccludedArguments(&oa);
    #pragma omp parallel for reduction(+:facing,lit) schedule(dynamic,1024)
    for(size_t i=0;i<nf;++i){
        double c=dot(fn[i],sun); if(c<=gc) continue; facing++;
        V3 o={{ctr[i][0]-sh[0]+lift*fn[i][0], ctr[i][1]-sh[1]+lift*fn[i][1], ctr[i][2]-sh[2]+lift*fn[i][2]}};
        RTCRay ray; ray.org_x=float(o[0]);ray.org_y=float(o[1]);ray.org_z=float(o[2]);
        ray.dir_x=float(sun[0]);ray.dir_y=float(sun[1]);ray.dir_z=float(sun[2]);
        ray.tnear=0.f; ray.tfar=1e12f; ray.mask=0xFFFFFFFF;ray.flags=0;ray.time=0.f;
        RTCOccludedArguments la; rtcInitOccludedArguments(&la);
        rtcOccluded1(sc,&ray,&la); bool vis=(ray.tfar>=0.0f);
        if(vis){lit++; litflag[i]=1;}
    }
    std::cout<<"lift="<<lift<<"m graze_cos="<<gc<<" : Sun-facing="<<facing<<"  LIT="<<lit
             <<"  ("<<(100.0*lit/std::max(1L,facing))<<"% of facing)\n";
    if(const char* op=std::getenv("ILLUM_OUT")){ std::ofstream o(op,std::ios::binary); o.write(litflag.data(),nf); }
    rtcReleaseScene(sc);rtcReleaseDevice(dev); return 0;
}
