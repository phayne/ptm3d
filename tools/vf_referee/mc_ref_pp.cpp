/**
 * @file mc_ref_pp.cpp
 * @brief Offline Monte Carlo estimate of per-partner view factors, for cross-checking
 *        the engine's view-factor matrix.
 *
 * For each listed face, nrays cosine-weighted directions are drawn over the hemisphere
 * of its oriented normal from the face centroid (Halton bases 2 and 3, so a run is
 * reproducible) and traced with Embree. The hit fraction h_j / nrays of each face j
 * hit estimates the view factor from the centroid of face i to face j, a point
 * approximation of F_ij. assemble_vf.py symmetrizes the partner records
 * into a reciprocal sparse matrix.
 *
 * Usage: mc_ref_pp <mesh.ply> <tmax.bin> <facelist.txt> <nrays> [offset_m=1e-4]
 *        [keps=0.2] [min_hits_or_frac=1e-5] [outbin=pp_out.bin]
 *
 * Faces are oriented by the engine's rule (mesh/face_orientation.h): radial_per_face,
 * or winding_majority when PTM_ILLUM_TRUE_NORMALS starts with 1, t, T, y or Y, as in the
 * engine's illumination. Environment variables:
 * - PTM_PP_ORIENT=engine (default) or raw (trace the mesh winding unchanged).
 * - PTM_PP_ORIENT_MAX_REVERSED_PCT (default 1): reversing more than this percentage of
 *   faces relative to the winding stops the run with exit 5, unless
 *   PTM_PP_ORIENT_EXPECT_REVERSAL=1.
 * - PTM_PP_RING_PLY: a second mesh that only occludes. Its hits block a ray (not sky)
 *   and are never recorded as partners, so every partner index is a core face index.
 *   Ring hits are told apart by Embree geomID, not primID.
 * - PTM_PP_NO_BACKFACE_CULL=1: record hits on the back of a core face as partners
 *   (for comparison only, wrong on open meshes).
 *
 * Outputs: stdout gets one row per face "face SumF F_sky F_warm384 Qir nkept". outbin gets,
 * per face, an int32 face index, an int32 partner count, then (int32 j, float32 h_j/nrays)
 * per kept partner. stderr gets diagnostics and one "# STATS {json}" line read by vf_stats.py.
 * Exit status: 0 success, 2 usage or bad PTM_PP_ORIENT, 3 unreadable input mesh or
 * tmax.bin, 4 failed write of an output, 5 unacknowledged orientation reversal.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cmath>
#include <vector>
#include <array>
#include <string>
#include <fstream>
#include <sstream>
#include <embree4/rtcore.h>
#include "../../src/cpp/mesh/face_orientation.h"  // shared with the engine
#include <unordered_map>
#include <algorithm>  // std::max/min({...}) overloads (not included transitively by libstdc++)
#include <chrono>
using V3=std::array<double,3>;

/**
 * @brief Report a failed output operation and exit with status 4.
 *
 * Every open, write, flush and close of an output is checked, so a full disk or a quota
 * cannot leave a truncated partner file behind an exit status of 0.
 *
 * @param what  Name of the failed call
 * @param path  File it was called on
 */
[[noreturn]] static void write_fail(const char* what,const char* path){
    fprintf(stderr,"FATAL: %s failed for '%s': %s (errno %d). Output is incomplete; "
                   "refusing to exit 0.\n",what,path,std::strerror(errno),errno);
    std::exit(4); }
/// Write n bytes from p to f, or exit through write_fail().
static void wr(const void* p,size_t n,FILE* f,const char* path){
    if(std::fwrite(p,n,1,f)!=1) write_fail("fwrite",path); }
/// Dot product.
static double dot(const V3&a,const V3&b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
/// Cross product a x b.
static V3 cross(const V3&a,const V3&b){return{{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}};}
/// Unit vector along a (a unchanged if its length is 0).
static V3 nrm(const V3&a){double L=std::sqrt(dot(a,a));return L>0?V3{{a[0]/L,a[1]/L,a[2]/L}}:a;}
/// Element i of the Halton (radical-inverse) sequence in base b, in [0, 1).
static double halton(int i,int b){double f=1,r=0; while(i>0){f/=b; r+=f*(i%b); i/=b;} return r;}

/// Triangle mesh: vertex positions [m] and vertex indices of each face.
struct Mesh { std::vector<V3> V; std::vector<std::array<int,3>> F; };
/**
 * @brief Size in bytes of a PLY scalar type.
 * @param ty   PLY type name (char, uchar, short, ushort, int, uint, float, double or the
 *             sized aliases such as int32 and float64)
 * @param tag  Mesh label for messages
 * @return 1, 2, 4 or 8. An unknown type exits with status 3.
 */
static int ply_typesize(const std::string& ty,const char* tag){
    if(ty=="float"||ty=="float32"||ty=="int"||ty=="int32"||ty=="uint"||ty=="uint32")return 4;
    if(ty=="double"||ty=="float64")return 8;
    if(ty=="short"||ty=="ushort"||ty=="int16"||ty=="uint16")return 2;
    if(ty=="char"||ty=="uchar"||ty=="int8"||ty=="uint8")return 1;
    fprintf(stderr,"FATAL[%s]: unknown PLY property type '%s' -- cannot prove byte layout; refusing to guess.\n",tag,ty.c_str());
    std::exit(3);
}
/// Unsigned integer from n little-endian bytes.
static unsigned long ply_rd_le(const unsigned char* b,int n){
    unsigned long v=0; for(int k=n-1;k>=0;--k) v=(v<<8)|b[k]; return v; }
/**
 * @brief Read a binary little-endian PLY triangle mesh, checking its layout against the file size.
 *
 * The vertex stride and the face record size (scalar properties before and after the
 * vertex_indices list, count and index types) are taken from the header, and the
 * predicted size header + nv vstride + nf face_stride must equal the file size. Vertex
 * x, y, z may be float or double. ASCII PLY, an unknown property type, missing x/y/z, a
 * face that is not a triangle, an index out of range or a non-finite coordinate (in a
 * sample of about 1000 vertices) exits with status 3. Vertex radii far from the lunar
 * radius only produce a warning, since local-frame meshes are valid input.
 *
 * @param path  PLY file
 * @param tag   Label for messages ("core" or "ring")
 * @return The mesh, in file order.
 */
static Mesh loadPLY(const char* path,const char* tag){
    std::ifstream f(path,std::ios::binary);
    if(!f){ fprintf(stderr,"FATAL[%s]: cannot open PLY '%s'\n",tag,path); std::exit(3); }
    std::string line,cur_elem; size_t nv=0,nf=0;
    struct Prop{std::string name,type;};
    std::vector<Prop> vprops;                 // vertex scalar props, in order
    std::vector<std::string> face_lead,face_trail; bool have_list=false; std::string fcnt_t,fidx_t;
    bool fmt_seen=false,is_le=false;
    while(std::getline(f,line)){ if(!line.empty()&&line.back()=='\r')line.pop_back();
        std::istringstream is(line); std::string t; is>>t;
        if(t=="format"){ std::string fm; is>>fm; fmt_seen=true; is_le=(fm=="binary_little_endian");
            if(fm=="ascii"){ fprintf(stderr,"FATAL[%s]: ascii PLY not supported (need binary_little_endian)\n",tag); std::exit(3);} }
        else if(t=="element"){ std::string w; size_t n; is>>w>>n; cur_elem=w; if(w=="vertex")nv=n; else if(w=="face")nf=n; }
        else if(t=="property"){ std::string a; is>>a;
            if(a=="list"){ std::string ct,it,nm; is>>ct>>it>>nm; if(cur_elem=="face"){fcnt_t=ct;fidx_t=it;have_list=true;} }
            else if(cur_elem=="vertex"){ std::string nm; is>>nm; vprops.push_back({nm,a}); }
            else if(cur_elem=="face"){ std::string nm; is>>nm; (have_list?face_trail:face_lead).push_back(a); } }
        else if(t=="end_header") break; }
    if(!fmt_seen||!is_le){ fprintf(stderr,"FATAL[%s]: missing/unsupported PLY format line (need binary_little_endian)\n",tag); std::exit(3); }
    if(nv==0||nf==0){ fprintf(stderr,"FATAL[%s]: nv=%zu nf=%zu -- both must be > 0\n",tag,nv,nf); std::exit(3); }
    if(!have_list){ fprintf(stderr,"FATAL[%s]: face element has no 'property list ... vertex_indices'\n",tag); std::exit(3); }
    long long header_bytes=(long long)f.tellg();
    int vstride=0,x_off=-1,y_off=-1,z_off=-1; bool x_dbl=false,y_dbl=false,z_dbl=false;
    for(auto&pr:vprops){ bool dbl=(pr.type=="double"||pr.type=="float64");
        if(pr.name=="x"){x_off=vstride;x_dbl=dbl;} else if(pr.name=="y"){y_off=vstride;y_dbl=dbl;}
        else if(pr.name=="z"){z_off=vstride;z_dbl=dbl;}
        vstride+=ply_typesize(pr.type,tag); }
    if(x_off<0||y_off<0||z_off<0){ fprintf(stderr,"FATAL[%s]: vertex x/y/z not all present in header\n",tag); std::exit(3); }
    int fcnt_sz=ply_typesize(fcnt_t,tag),fidx_sz=ply_typesize(fidx_t,tag);
    int lead=0; for(auto&t:face_lead) lead+=ply_typesize(t,tag);
    int trail=0; for(auto&t:face_trail) trail+=ply_typesize(t,tag);
    long long face_stride=(long long)lead+fcnt_sz+3LL*fidx_sz+trail; // triangles only, checked per face below
    long long predicted=header_bytes+(long long)nv*vstride+(long long)nf*face_stride;
    f.seekg(0,std::ios::end); long long actual=(long long)f.tellg(); f.seekg(header_bytes);
    fprintf(stderr,"# PLY[%s] %s\n#   nv=%zu vstride=%d (x@%d%s y@%d%s z@%d%s)  nf=%zu faceStride=%lld (lead=%d cnt=%d idx=%d*3 trail=%d)  header=%lld\n",
            tag,path,nv,vstride,x_off,x_dbl?"d":"f",y_off,y_dbl?"d":"f",z_off,z_dbl?"d":"f",nf,face_stride,lead,fcnt_sz,fidx_sz,trail,header_bytes);
    if(predicted!=actual){
        fprintf(stderr,"FATAL[%s]: byte layout NOT proven -- predicted %lld != actual filesize %lld (delta=%lld).\n"
                       "         Deduced layout does not reproduce the file exactly; refusing to misread.\n",
                tag,predicted,actual,actual-predicted); std::exit(3); }
    Mesh M; M.V.resize(nv); std::vector<char> vb(vstride);
    for(size_t i=0;i<nv;++i){ f.read(vb.data(),vstride);
        double x=x_dbl? *(double*)(vb.data()+x_off):(double)*(float*)(vb.data()+x_off);
        double y=y_dbl? *(double*)(vb.data()+y_off):(double)*(float*)(vb.data()+y_off);
        double z=z_dbl? *(double*)(vb.data()+z_off):(double)*(float*)(vb.data()+z_off);
        M.V[i]={{x,y,z}}; }
    M.F.resize(nf); std::vector<char> lb(lead>0?lead:1),tb(trail>0?trail:1);
    unsigned char cbuf[8],ibuf[8];
    for(size_t i=0;i<nf;++i){ if(lead>0) f.read(lb.data(),lead);
        f.read((char*)cbuf,fcnt_sz); unsigned long cnt=ply_rd_le(cbuf,fcnt_sz);
        if(cnt!=3){ fprintf(stderr,"FATAL[%s]: face %zu has %lu vertices -- tool requires a triangulated mesh\n",tag,i,cnt); std::exit(3); }
        int id[3]; for(int k=0;k<3;++k){ f.read((char*)ibuf,fidx_sz); id[k]=(int)ply_rd_le(ibuf,fidx_sz); }
        if(trail>0) f.read(tb.data(),trail);
        if(id[0]<0||id[1]<0||id[2]<0||(size_t)id[0]>=nv||(size_t)id[1]>=nv||(size_t)id[2]>=nv){
            fprintf(stderr,"FATAL[%s]: face %zu vertex index out of range (%d,%d,%d) nv=%zu\n",tag,i,id[0],id[1],id[2],nv); std::exit(3); }
        M.F[i]={{id[0],id[1],id[2]}}; }
    // Spot-check of about 1000 vertices: a non-finite coordinate exits, radii far from the
    // lunar radius only warn (local-frame meshes are valid input)
    { double rmin=1e300,rmax=0; size_t step=std::max<size_t>(1,nv/1000),ns=0;
      for(size_t i=0;i<nv;i+=step){ double r=std::sqrt(dot(M.V[i],M.V[i]));
          if(!std::isfinite(r)){ fprintf(stderr,"FATAL[%s]: non-finite vertex coordinate at vertex %zu\n",tag,i); std::exit(3);}
          rmin=std::min(rmin,r); rmax=std::max(rmax,r); ++ns; }
      fprintf(stderr,"# PLY[%s] radius spot-check (n=%zu): min=%.1f max=%.1f m\n",tag,ns,rmin,rmax);
      if(rmax<1.0e6||rmin>2.5e6) fprintf(stderr,"# WARN[%s]: vertex radii not near lunar (~1.737e6 m) -- non-lunar body or local frame?\n",tag); }
    return M;
}

/**
 * @brief Sweep the listed faces and write their view-factor estimates.
 *
 * Arguments: mesh.ply, tmax.bin (int32 count then float32 temperature per face [K],
 * used only for the F_warm384 and Qir columns), facelist.txt (face indices, whitespace
 * separated), nrays, and optionally offset_m (ray start offset along the ray [m],
 * default 1e-4), keps (self-relief threshold as a fraction of the median edge, default
 * 0.2), min_hits_or_frac (default 1e-5) and outbin (default pp_out.bin).
 *
 * @param argc  Number of command-line arguments, at least 5
 * @param argv  mesh.ply, tmax.bin, facelist.txt, nrays, then the optional offset_m, keps,
 *              min_hits_or_frac and outbin described above
 * @return Exit status as listed in the file header.
 */
int main(int argc,char**argv){
    if(argc<5){fprintf(stderr,"usage: mc_ref mesh.ply tmax.bin facelist.txt nrays [offset_m] [keps] [min_hits_or_legacy_frac] [outbin]\n"
                              "  env PTM_PP_RING_PLY=<ring.ply>  ring occluder (blocked, never a recorded partner)\n");return 2;}
    const auto wall_t0=std::chrono::steady_clock::now();
    const char* ply=argv[1]; const char* tf=argv[2]; const char* fl=argv[3]; int NR=atoi(argv[4]);
    double OFF=(argc>5)?atof(argv[5]):1e-4; double KEPS=(argc>6)?atof(argv[6]):0.2;
    double THR_ARG=(argc>7)?atof(argv[7]):1e-5; const char* OUTB=(argc>8)?argv[8]:"pp_out.bin";
    // A partner is kept when it received at least MIN_HITS hits. An argument >= 1 is that
    // count, so the smallest kept view factor, MIN_HITS/NR, falls as NR grows. An argument
    // < 1 is a fraction of the rays, converted to MIN_HITS = max(1, round(frac * NR))
    // (1e-5 at NR = 200000 gives 2), so the smallest kept view factor stays near frac at any
    // NR. assemble_vf.py's 'tried' divisor needs a count of 1.
    long MIN_HITS = (THR_ARG>=1.0) ? (long)llround(THR_ARG)
                                    : std::max(1L, (long)llround(THR_ARG*NR));
    fprintf(stderr,"# keep-rule: MIN_HITS=%ld (from THR_ARG=%.6g, NR=%d)\n",MIN_HITS,THR_ARG,NR);

    // ---- core mesh ----
    Mesh core=loadPLY(ply,"core");
    size_t nv=core.V.size(), nf=core.F.size();
    std::vector<V3>& Vv=core.V; std::vector<std::array<int,3>>& Fc=core.F;

    // ---- optional ring occluder (env PTM_PP_RING_PLY) ----
    const char* ringpath=getenv("PTM_PP_RING_PLY");
    bool hasRing = ringpath && ringpath[0];
    Mesh ring; if(hasRing){ ring=loadPLY(ringpath,"ring");
        fprintf(stderr,"# RING occluder attached: %s (%zu verts, %zu faces) -- hits BLOCK the ray but are NEVER recorded as partners\n",
                ringpath,ring.V.size(),ring.F.size()); }

    std::vector<V3> ctr(nf),nn(nf); std::vector<double> edge(nf);
    for(size_t i=0;i<nf;++i){ const V3&a=Vv[Fc[i][0]],&b=Vv[Fc[i][1]],&c=Vv[Fc[i][2]];
        ctr[i]={{(a[0]+b[0]+c[0])/3,(a[1]+b[1]+c[1])/3,(a[2]+b[2]+c[2])/3}};
        V3 e1={{b[0]-a[0],b[1]-a[1],b[2]-a[2]}},e2={{c[0]-a[0],c[1]-a[1],c[2]-a[2]}},e3={{c[0]-b[0],c[1]-b[1],c[2]-b[2]}};
        V3 n=nrm(cross(e1,e2)); nn[i]=n; /* winding normal, oriented below */
        double l1=std::sqrt(dot(e1,e1)),l2=std::sqrt(dot(e2,e2)),l3=std::sqrt(dot(e3,e3));
        double mx=std::max({l1,l2,l3}),mn=std::min({l1,l2,l3}); edge[i]=l1+l2+l3-mx-mn; }  // median edge
    // ---- orient every face by the engine's rule ----
    // nn[] is both the launch-hemisphere axis and the back-face test normal, so this one sign
    // flip puts the whole sweep on the surface side the engine illuminates. A face the rule
    // keeps (sign +1) is traced along its winding.
    ptm::orient::FaceOrientation ORI;
    { const char* om=getenv("PTM_PP_ORIENT"); const std::string mode=(om&&om[0])?om:"engine";
      if(mode=="raw"){
          ORI.rule="raw_winding"; ORI.rule_requested="raw_winding"; ORI.n_faces=nf; ORI.sign.assign(nf,1);
          ORI.digest=ptm::orient::signDigest(ORI.sign);
          fprintf(stderr,"# *** WARNING: PTM_PP_ORIENT=raw -- tracing along the RAW winding (the behavior "
                         "before the shared surface-side rule). On an inward-wound mesh this is the UNDERSIDE view factor. "
                         "A/B and v4 reproduction only; the engine will refuse the resulting CSR unless its "
                         "own orientation equals the raw winding on every face. ***\n");
      } else if(mode=="engine"){
          ORI=ptm::orient::computeFaceOrientation(Vv,Fc,ptm::orient::trueNormalsRequestedFromEnv());
      } else { fprintf(stderr,"FATAL: PTM_PP_ORIENT='%s' (allowed: engine, raw)\n",om); std::exit(2); } }
    for(size_t i=0;i<nf;++i) if(ORI.sign[i]<0) nn[i]={{-nn[i][0],-nn[i][1],-nn[i][2]}};
    const double ORI_REV_PCT = nf ? 100.0*double(ORI.n_reversed)/double(nf) : 0.0;
    fprintf(stderr,"# ORIENTATION rule=%s requested=%s reversed=%zu/%zu (%.3f%%) inconsistent_half_edges=%zu "
                   "fell_back=%d digest=%s\n",ORI.rule.c_str(),ORI.rule_requested.c_str(),ORI.n_reversed,nf,
            ORI_REV_PCT,ORI.inconsistent,ORI.fell_back?1:0,ptm::orient::hex16(ORI.digest).c_str());
    if(ORI.fell_back)
        fprintf(stderr,"# WARN: winding_majority was requested (PTM_ILLUM_TRUE_NORMALS) but %zu manifold half-edges "
                       "are inconsistent (> 1%% of faces); using radial_per_face, exactly as the engine does.\n",
                ORI.inconsistent);
    // A mesh wound against the engine's surface side stops the run unless acknowledged
    { double maxpct=1.0; if(const char* e=getenv("PTM_PP_ORIENT_MAX_REVERSED_PCT")) maxpct=atof(e);
      const char* ack=getenv("PTM_PP_ORIENT_EXPECT_REVERSAL"); const bool acked=ack&&ack[0]=='1';
      if(ORI_REV_PCT>maxpct){
          if(!acked){
              fprintf(stderr,"FATAL: orientation rule %s REVERSES %.3f%% of faces relative to the raw winding "
                             "(limit %.3g%%, PTM_PP_ORIENT_MAX_REVERSED_PCT). The mesh is wound against the "
                             "engine's surface side. If that is expected, set "
                             "PTM_PP_ORIENT_EXPECT_REVERSAL=1 to proceed on the engine's side.\n",
                      ORI.rule.c_str(),ORI_REV_PCT,maxpct);
              std::exit(5);
          }
          fprintf(stderr,"# *** WARNING: orientation REVERSES %.3f%% of faces relative to the raw winding "
                         "(acknowledged by PTM_PP_ORIENT_EXPECT_REVERSAL=1): tracing the ENGINE's surface side. ***\n",
                  ORI_REV_PCT);
      } }
    // Embree takes float32 vertices, so both meshes are shifted to the center of the core's
    // bounding box to keep body-centered coordinates precise
    V3 bbmin=Vv[0],bbmax=Vv[0]; for(auto&v:Vv)for(int k=0;k<3;++k){if(v[k]<bbmin[k])bbmin[k]=v[k];if(v[k]>bbmax[k])bbmax[k]=v[k];}
    V3 sh={{0.5*(bbmin[0]+bbmax[0]),0.5*(bbmin[1]+bbmax[1]),0.5*(bbmin[2]+bbmax[2])}};
    RTCDevice dev=rtcNewDevice(nullptr); RTCScene sc=rtcNewScene(dev); rtcSetSceneFlags(sc,RTC_SCENE_FLAG_ROBUST);
    RTCGeometry g=rtcNewGeometry(dev,RTC_GEOMETRY_TYPE_TRIANGLE);
    float* vb=(float*)rtcSetNewGeometryBuffer(g,RTC_BUFFER_TYPE_VERTEX,0,RTC_FORMAT_FLOAT3,12,nv);
    for(size_t i=0;i<nv;++i){vb[3*i]=float(Vv[i][0]-sh[0]);vb[3*i+1]=float(Vv[i][1]-sh[1]);vb[3*i+2]=float(Vv[i][2]-sh[2]);}
    unsigned* ib=(unsigned*)rtcSetNewGeometryBuffer(g,RTC_BUFFER_TYPE_INDEX,0,RTC_FORMAT_UINT3,12,nf);
    for(size_t i=0;i<nf;++i){ib[3*i]=Fc[i][0];ib[3*i+1]=Fc[i][1];ib[3*i+2]=Fc[i][2];}
    rtcCommitGeometry(g); unsigned core_geom=rtcAttachGeometry(sc,g); rtcReleaseGeometry(g);
    unsigned ring_geom=RTC_INVALID_GEOMETRY_ID;
    if(hasRing){ size_t rnv=ring.V.size(),rnf=ring.F.size();
        RTCGeometry rg=rtcNewGeometry(dev,RTC_GEOMETRY_TYPE_TRIANGLE);
        float* rvb=(float*)rtcSetNewGeometryBuffer(rg,RTC_BUFFER_TYPE_VERTEX,0,RTC_FORMAT_FLOAT3,12,rnv);
        for(size_t i=0;i<rnv;++i){rvb[3*i]=float(ring.V[i][0]-sh[0]);rvb[3*i+1]=float(ring.V[i][1]-sh[1]);rvb[3*i+2]=float(ring.V[i][2]-sh[2]);}
        unsigned* rib=(unsigned*)rtcSetNewGeometryBuffer(rg,RTC_BUFFER_TYPE_INDEX,0,RTC_FORMAT_UINT3,12,rnf);
        for(size_t i=0;i<rnf;++i){rib[3*i]=ring.F[i][0];rib[3*i+1]=ring.F[i][1];rib[3*i+2]=ring.F[i][2];}
        rtcCommitGeometry(rg); ring_geom=rtcAttachGeometry(sc,rg); rtcReleaseGeometry(rg);
        fprintf(stderr,"# geomID: core=%u ring=%u\n",core_geom,ring_geom); }
    rtcCommitScene(sc);
    // Per-face temperature [K] for the F_warm384 and Qir columns. A short file or a header
    // count that differs from the face count only warns, and missing values read as 0.
    std::vector<float> tmax(nf,0.f);
    { std::ifstream t(tf,std::ios::binary);
      if(!t){ fprintf(stderr,"FATAL: cannot open tmax.bin '%s'\n",tf); std::exit(3); }
      t.seekg(0,std::ios::end); long long tsz=(long long)t.tellg(); t.seekg(0);
      long long need=4+(long long)nf*4;
      if(tsz<need) fprintf(stderr,"# WARN: tmax.bin '%s' is %lld B < expected %lld B (4 + nf*4); missing tail read as 0 (Qir/F_warm undercounted)\n",tf,tsz,need);
      int h=0; t.read((char*)&h,4);
      if(h!=(int)nf && h!=0) fprintf(stderr,"# WARN: tmax.bin header count %d != mesh face count %zu\n",h,nf);
      t.read((char*)tmax.data(),nf*4); }
    // Stefan-Boltzmann constant [W m^-2 K^-4] and emissivity for the Qir column
    const double SIG=5.670374419e-8, EPS=0.95;
    std::vector<long> want; { std::ifstream L(fl); long x; while(L>>x)want.push_back(x); }
    // Back-face cull, on by default. A ray that strikes the back of a core face has reached
    // the underside of an opaque one-sided surface. That face cannot exchange radiation with
    // the source, so it is not a partner, but the ray is blocked (not sky), as by a ring
    // hit. The test is n_j . d >= 0, with n_j the oriented normal of the face hit and d the
    // ray direction. On a mesh with inconsistent winding a real partner reads as back-facing
    // and its flux is lost, so the count is always reported and a large fraction points to
    // the winding. PTM_PP_NO_BACKFACE_CULL=1 records such hits as partners (comparison only).
    bool BACKCULL=true;
    if(const char* e=std::getenv("PTM_PP_NO_BACKFACE_CULL")) if(e[0]=='1'){
        BACKCULL=false;
        fprintf(stderr,"# *** WARNING: PTM_PP_NO_BACKFACE_CULL=1 -- back-face hits are recorded as "
                       "radiative partners. This is the pre-2026-08-19 behavior and is PHYSICALLY "
                       "WRONG on open meshes. A/B measurement only. ***\n"); }
    fprintf(stderr,"# CORRECTED referee: offset=%.6g m  keps=%.3f  nrays=%d%s  backface_cull=%s\n",
            OFF,KEPS,NR,hasRing?"  (+ring occluder)":"",BACKCULL?"ON":"OFF");
    // nkept is the number of partners kept for the face (its record count in outbin), so
    // nnz per face can also be read from stdout alone
    printf("# face SumF F_sky F_warm384 Qir nkept\n");
    RTCIntersectArguments ia; rtcInitIntersectArguments(&ia);
    long ring_total=0, ray_total=0, back_total=0, backseen_total=0;
    FILE* fb=nullptr;   // partner .bin, opened at the first record
    // Sweep totals for the STATS line on stderr
    long terr_total=0, faces_swept=0, partners_seen=0, partners_kept=0, max_kept=0;
    // Face indices outside [0, nf) in the list are skipped. Each face gets an orthonormal
    // frame (bx, by, ax) about its oriented normal ax.
    for(long pf:want){ if(pf<0||pf>=(long)nf)continue; const V3&c=ctr[pf]; V3 ax=nn[pf]; double heps=KEPS*edge[pf];
        V3 t=(std::fabs(ax[2])<0.9)?V3{{0,0,1}}:V3{{1,0,0}}; V3 bx=nrm(cross(ax,t)),by=cross(ax,bx);
        long terr=0,warm=0,tot=0,ringhit=0,backhit=0,backseen=0; double Qir=0; std::unordered_map<int,long> hits;
        for(int s=0;s<NR;++s){
            // Cosine-weighted direction: sin(theta) = sqrt(u1), cos(theta) = sqrt(1 - u1),
            // azimuth 2 pi u2, with (u1, u2) from the Halton sequence
            double u1=halton(s+1,2),u2=halton(s+1,3), rr=std::sqrt(u1),ph=2*M_PI*u2;
            V3 d=nrm({{ rr*std::cos(ph)*bx[0]+rr*std::sin(ph)*by[0]+std::sqrt(1-u1)*ax[0],
                        rr*std::cos(ph)*bx[1]+rr*std::sin(ph)*by[1]+std::sqrt(1-u1)*ax[1],
                        rr*std::cos(ph)*bx[2]+rr*std::sin(ph)*by[2]+std::sqrt(1-u1)*ax[2] }});
            tot++;
            // Rise march: a hit whose rise along ax is below heps = keps * median edge, or on
            // the launch face itself, is the face's own relief. The ray restarts 1e-5 m past
            // it, up to 32 casts. hitface: >= 0 partner face, -1 sky (also after 32 casts),
            // -2 ring occlusion, -3 back face.
            double tstart=OFF; int steps=0; long hitface=-1;
            while(steps++<32){
                RTCRayHit rh; std::memset(&rh,0,sizeof(rh));
                rh.ray.org_x=float(c[0]-sh[0]+tstart*d[0]);rh.ray.org_y=float(c[1]-sh[1]+tstart*d[1]);rh.ray.org_z=float(c[2]-sh[2]+tstart*d[2]);
                rh.ray.dir_x=float(d[0]);rh.ray.dir_y=float(d[1]);rh.ray.dir_z=float(d[2]);
                rh.ray.tnear=0.f;rh.ray.tfar=1e12f;rh.ray.mask=0xFFFFFFFF;rh.hit.geomID=RTC_INVALID_GEOMETRY_ID;
                rtcIntersect1(sc,&rh,&ia);
                if(rh.hit.geomID==RTC_INVALID_GEOMETRY_ID){hitface=-1;break;}  // sky
                bool isCore=(rh.hit.geomID==core_geom);
                unsigned p=rh.hit.primID; double thit=tstart+rh.ray.tfar;
                V3 P={{c[0]+thit*d[0], c[1]+thit*d[1], c[2]+thit*d[2]}};
                double rise=dot(V3{{P[0]-c[0],P[1]-c[1],P[2]-c[2]}}, ax);  // out-of-plane rise from face pf
                // A ring hit is never the launch face (the p == pf test applies to core hits
                // only). Above the relief floor it blocks the ray without becoming a partner.
                if(rise>=heps && !(isCore && (long)p==pf)){
                    // Back-face hits are counted whether or not the cull is on, so both
                    // settings report the same population
                    if(isCore && dot(nn[p],d)>=0.0){
                        backseen++;
                        if(BACKCULL){ hitface=-3; break; }
                    }
                    hitface = isCore ? (long)p : -2; break;
                }
                tstart=thit+1e-5;  // own relief: restart past it
            }
            if(hitface>=0){ terr++; double Tj=tmax[hitface]; if(Tj>384.f)warm++; Qir+=SIG*Tj*Tj*Tj*Tj; hits[hitface]++; }
            else if(hitface==-2){ ringhit++; }  // occluded by ring: not sky, not a partner
            else if(hitface==-3){ backhit++; }  // opaque back side: not sky, not a partner
        }
        // SumF = terrain hits / rays (all partners, kept or not). F_sky counts only rays that
        // reached space, so it equals 1 - SumF when no ring or back-face hit occurred.
        // F_warm384 = fraction of rays hitting a face with tmax > 384 K.
        // Qir = eps^2 sigma <T_j^4> over all rays, with T_j = 0 for rays that hit no core face
        // [W m^-2].
        double SumF=double(terr)/tot, Fsky=double(tot-terr-ringhit-backhit)/tot, Fw=double(warm)/tot, Qir_abs=EPS*EPS*(Qir/tot);
        long nkept=0; for(auto&kv:hits) if(kv.second>=MIN_HITS) ++nkept;
        printf("%7ld %.4f %.4f %.4f %.1f %ld\n",pf,SumF,Fsky,Fw,Qir_abs,nkept);
        ring_total+=ringhit; ray_total+=tot; back_total+=backhit; backseen_total+=backseen;
        terr_total+=terr; ++faces_swept; partners_seen+=(long)hits.size();
        { long kept=0; for(auto&kv:hits) if(kv.second>=MIN_HITS) ++kept;
          partners_kept+=kept; if(kept>max_kept) max_kept=kept; }
        // Partner record: face, count, then (j, h_j/NR) for each partner with >= MIN_HITS hits,
        // in hash-map order, flushed after each face
        { if(!fb){ fb=fopen(OUTB,"wb"); if(!fb) write_fail("fopen",OUTB); }
          int nnz=0; for(auto&kv:hits){ if(kv.second>=MIN_HITS) nnz++; }
          int src=(int)pf; wr(&src,4,fb,OUTB); wr(&nnz,4,fb,OUTB);
          for(auto&kv:hits){ double F=(double)kv.second/tot; if(kv.second>=MIN_HITS){ int j=kv.first; float ff=(float)F; wr(&j,4,fb,OUTB); wr(&ff,4,fb,OUTB);} }
          if(fflush(fb)!=0) write_fail("fflush",OUTB); }
    }
    if(hasRing) fprintf(stderr,"# RING summary: %ld ring-occlusion hits over %ld rays (%.4f) -- none recorded as partners\n",
                        ring_total,ray_total,ray_total?double(ring_total)/ray_total:0.0);
    // Always reported, including zero. A closed mesh shows 0, and a large fraction on an open
    // mesh points first to the mesh winding.
    fprintf(stderr,"# BACKFACE summary: cull=%s  %ld back-side hits DETECTED over %ld rays (%.6f); "
                   "%ld BLOCKED (not sky, not a partner), %ld recorded as partners anyway%s\n",
            BACKCULL?"ON":"OFF",backseen_total,ray_total,
            ray_total?double(backseen_total)/ray_total:0.0,back_total,backseen_total-back_total,
            BACKCULL?"":"  <-- PHYSICALLY WRONG, cull disabled by env");
    // One machine-readable line with the ray accounting and wall time of this process (one
    // chunk of a sweep), read by vf_stats.py
    { const double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-wall_t0).count();
      const long sky=ray_total-terr_total-ring_total-back_total;
      fprintf(stderr,"# STATS {\"n_faces_mesh\":%zu,\"faces_swept\":%ld,\"nrays\":%d,\"min_hits\":%ld,"
                     "\"rays_total\":%ld,\"terrain_hits\":%ld,\"ring_blocked\":%ld,\"backface_blocked\":%ld,"
                     "\"backface_seen\":%ld,\"sky\":%ld,\"partners_seen\":%ld,\"partners_kept\":%ld,"
                     "\"max_partners_kept\":%ld,\"wall_s\":%.3f,\"orientation_rule\":\"%s\",\"orientation_reversed\":%zu,"
                     "\"orientation_digest\":\"%s\"}\n",
              nf,faces_swept,NR,MIN_HITS,ray_total,terr_total,ring_total,back_total,backseen_total,sky,
              partners_seen,partners_kept,max_kept,wall,ORI.rule.c_str(),ORI.n_reversed,
              ptm::orient::hex16(ORI.digest).c_str()); }
    if(fb && fclose(fb)!=0) write_fail("fclose",OUTB);
    if(fflush(stdout)!=0 || ferror(stdout)) write_fail("stdout write","<stdout>");
    rtcReleaseScene(sc);rtcReleaseDevice(dev); return 0;
}
