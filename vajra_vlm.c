#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <jpeglib.h>
#include <png.h>

static inline int clamp_i32(int v,int lo,int hi){return (v<lo)?lo:((v>hi)?hi:v);}
static inline uint8_t baud_sobel_v11(int gx,int gy){uint32_t ax=(uint32_t)(gx<0?-gx:gx),ay=(uint32_t)(gy<0?-gy:gy);uint32_t M=ax>ay?ax:ay,m=ax>ay?ay:ax;uint32_t a=M-(M>>3)+(m>>1);uint32_t mag=(M>a?M:a)>>2;return (uint8_t)(mag>255u?255u:mag);}
static inline int oai_tok_exact(int w,int h){if(w>2048||h>2048){if(w>=h){h=(int)(((int64_t)h*2048)/w);w=2048;}else{w=(int)(((int64_t)w*2048)/h);h=2048;}}int s=w<h?w:h;if(s>768){w=(int)(((int64_t)w*768)/s);h=(int)(((int64_t)h*768)/s);}return 85+170*((w+511)>>9)*((h+511)>>9);}
typedef struct{int nw,nh,median_stem_px,median_band_h,p15_band_h,orig_tokens,new_tokens,bypass;}CropPlan;

static void align_vastu8(uint8_t* keep,int len){int first=-1,last=-1;for(int i=0;i<len;i++){if(keep[i]){if(first<0)first=i;last=i;}}if(first<0)return;
    int as=first&~7;for(int i=as;i<first;i++)keep[i]=1;int cnt=0;for(int i=0;i<len;i++)if(keep[i])cnt++;int rem=cnt&7;
    if(rem){int need=8-rem;for(int i=last+1;i<len&&need>0;i++){if(!keep[i]){keep[i]=1;need--;}}for(int i=as-1;i>=0&&need>0;i--){if(!keep[i]){keep[i]=1;need--;}}}}

CropPlan collapse_sulba_v14(const uint8_t* rgb,int w,int h,uint8_t* keep_r,uint8_t* keep_c,int strict_ocr){
    CropPlan plan={w,h,4,20,20,oai_tok_exact(w,h),0,0};
    if(w<32||h<32){plan.bypass=1;plan.new_tokens=plan.orig_tokens;return plan;}
    size_t np=(size_t)w*h;uint8_t* L=(uint8_t*)malloc(np);uint8_t* E=(uint8_t*)calloc(np,1);
    if(!L||!E){free(L);free(E);plan.bypass=1;plan.new_tokens=plan.orig_tokens;return plan;}
    uint32_t lh[256]={0},eh[256]={0};
    for(size_t i=0;i<np;i++){uint8_t l=(uint8_t)((77u*rgb[i*3]+150u*rgb[i*3+1]+29u*rgb[i*3+2]+128u)>>8);L[i]=l;lh[l]++;}
    uint32_t mx=0;int bg=255;for(int b=0;b<256;b++)if(lh[b]>mx){mx=lh[b];bg=b;}
    for(int y=1;y<h-1;y++){const uint8_t* r0=L+(size_t)(y-1)*w;const uint8_t* r1=L+(size_t)y*w;const uint8_t* r2=L+(size_t)(y+1)*w;uint8_t* re=E+(size_t)y*w;
        for(int x=1;x<w-1;x++){int gx=(r0[x+1]+2*r1[x+1]+r2[x+1])-(r0[x-1]+2*r1[x-1]+r2[x-1]);int gy=(r2[x-1]+2*r2[x]+r2[x+1])-(r0[x-1]+2*r0[x]+r0[x+1]);uint8_t mag=baud_sobel_v11(gx,gy);re[x]=mag;eh[mag]++;}}
    uint64_t tg=((uint64_t)(w-2)*(uint64_t)(h-2)*85u)/100u,cum=0;uint8_t tau=12;
    for(int b=0;b<256;b++){cum+=eh[b];if(cum>=tg){tau=(uint8_t)(b<12?12:b);break;}}
    uint32_t* rf=(uint32_t*)calloc((size_t)h,4);uint32_t* cf=(uint32_t*)calloc((size_t)w,4);
    uint32_t stem_hist[32]={0};uint64_t total_stems=0,tot_edges=0;
    for(int y=1;y<h-1;y++){const uint8_t* rl=L+(size_t)y*w;const uint8_t* re=E+(size_t)y*w;int edge_run=0;
        for(int x=1;x<w-1;x++){int is_edge=(re[x]>=tau);int diff=(int)rl[x]-bg;int is_card=(diff<0?-diff:diff)>=12;
            if(is_edge){tot_edges++;edge_run++;}else{if(edge_run>=1&&edge_run<=12){stem_hist[edge_run]++;total_stems++;}edge_run=0;}
            if(is_edge||is_card){rf[y]++;cf[x]++;}}
        if(edge_run>=1&&edge_run<=12){stem_hist[edge_run]++;total_stems++;}}
    if(total_stems>0){uint64_t half=total_stems>>1,sc=0;for(int s=1;s<=12;s++){sc+=stem_hist[s];if(sc>=half){plan.median_stem_px=s;break;}}}
    int fr=w/100,fc=h/100;uint32_t band_hist[64]={0};uint32_t total_bands=0;
    memset(keep_r,0,(size_t)h);memset(keep_c,0,(size_t)w);
    int i=0;
    while(i<h){if(rf[i]>(uint32_t)fr){int j=i;while(j<h&&rf[j]>(uint32_t)fr){keep_r[j]=1;j++;}int bh=j-i;if(bh>=4&&bh<64){band_hist[bh]++;total_bands++;}i=j;}
        else{int j=i;while(j<h&&rf[j]<=(uint32_t)fr)j++;int kl=(j-i<=24)?(j-i):4;for(int k=0;k<kl;k++)keep_r[i+k]=1;i=j;}}
    if(total_bands>0){uint32_t hb=total_bands>>1,bc=0;for(int b=4;b<64;b++){bc+=band_hist[b];if(bc>=hb){plan.median_band_h=b;break;}}}
    if(total_bands>0){uint32_t tgt=(total_bands*15u)/100u;if(tgt==0&&total_bands>=3)tgt=1;uint32_t bc2=0;for(int b=4;b<64;b++){bc2+=band_hist[b];if(bc2>tgt){plan.p15_band_h=b;break;}}}
    i=0;while(i<w){if(cf[i]>(uint32_t)fc){keep_c[i++]=1;}else{int j=i;while(j<w&&cf[j]<=(uint32_t)fc)j++;int kl=(j-i<=24)?(j-i):4;for(int k=0;k<kl;k++)keep_c[i+k]=1;i=j;}}
    align_vastu8(keep_r,h);align_vastu8(keep_c,w);
    int nw=0,nh=0;for(int x=0;x<w;x++)if(keep_c[x])nw++;for(int y=0;y<h;y++)if(keep_r[y])nh++;
    uint64_t kept_edges=0;for(int y=1;y<h-1;y++){if(!keep_r[y])continue;const uint8_t* re=E+(size_t)y*w;for(int x=1;x<w-1;x++)if(keep_c[x]&&re[x]>=tau)kept_edges++;}
    int edge_loss=(kept_edges*100u<tot_edges*98u);
    int tw2=nw,th2=nh;
    if(plan.median_stem_px>=4&&plan.median_band_h>=18){int rw=tw2&511,rh=th2&511;
        if(tw2>512&&rw<=160&&(tw2-rw)*4>=tw2*3){tw2-=rw;}
        if(th2>512&&rh<=160&&(th2-rh)*4>=th2*3){th2-=rh;}}
    int new_tok=oai_tok_exact(tw2,th2);
    if(nw<32||nh<32||edge_loss||new_tok>=plan.orig_tokens||(strict_ocr&&plan.p15_band_h<=11)){plan.bypass=1;plan.nw=w;plan.nh=h;plan.new_tokens=plan.orig_tokens;}
    else{plan.nw=tw2;plan.nh=th2;plan.new_tokens=new_tok;}
    free(L);free(E);free(rf);free(cf);return plan;
}
void resize_q16(const uint8_t* src,int sw,int sh,uint8_t* dst,int dw,int dh){
    int* c0t=(int*)malloc((size_t)dw*4);int* c1t=(int*)malloc((size_t)dw*4);uint32_t* x0t=(uint32_t*)malloc((size_t)dw*4);uint32_t* x1t=(uint32_t*)malloc((size_t)dw*4);
    for(int dx=0;dx<dw;dx++){uint64_t x0=(((uint64_t)dx*(uint64_t)sw)<<16)/(uint64_t)dw,x1=(((uint64_t)(dx+1)*(uint64_t)sw)<<16)/(uint64_t)dw;x0t[dx]=(uint32_t)x0;x1t[dx]=(uint32_t)x1;c0t[dx]=(int)(x0>>16);int c1=(int)((x1+0xFFFFULL)>>16);c1t[dx]=c1>sw?sw:c1;}
    for(int dy=0;dy<dh;dy++){uint64_t y0=(((uint64_t)dy*(uint64_t)sh)<<16)/(uint64_t)dh,y1=(((uint64_t)(dy+1)*(uint64_t)sh)<<16)/(uint64_t)dh;int s0=(int)(y0>>16),s1=(int)((y1+0xFFFFULL)>>16);if(s1>sh)s1=sh;
        for(int dx=0;dx<dw;dx++){int c0=c0t[dx],c1=c1t[dx];uint32_t x0=x0t[dx],x1=x1t[dx];uint64_t ar=0,ag=0,ab=0,tw=0;
            for(int sy=s0;sy<s1;sy++){uint32_t wy=65536u;if(sy==s0)wy-=(uint32_t)(y0&0xFFFFULL);if(sy==s1-1&&(y1&0xFFFFULL)){wy=(uint32_t)(y1&0xFFFFULL)-(sy==s0?(uint32_t)(y0&0xFFFFULL):0u);}uint32_t wy8=wy>>8;
                const uint8_t* row=src+(size_t)sy*(size_t)sw*3;
                for(int sx=c0;sx<c1;sx++){uint32_t wx=65536u;if(sx==c0)wx-=(x0&0xFFFFu);if(sx==c1-1&&(x1&0xFFFFu)){wx=(x1&0xFFFFu)-(sx==c0?(x0&0xFFFFu):0u);}uint32_t wc=wy8*(wx>>8);ar+=(uint64_t)wc*row[sx*3];ag+=(uint64_t)wc*row[sx*3+1];ab+=(uint64_t)wc*row[sx*3+2];tw+=wc;}}
            if(tw>0){uint64_t inv=(1ULL<<32)/tw;size_t di=((size_t)dy*(size_t)dw+(size_t)dx)*3;dst[di]=(uint8_t)((ar*inv+(1ULL<<31))>>32);dst[di+1]=(uint8_t)((ag*inv+(1ULL<<31))>>32);dst[di+2]=(uint8_t)((ab*inv+(1ULL<<31))>>32);}}}
    free(c0t);free(c1t);free(x0t);free(x1t);
}
static int copy_file(const char* s,const char* d){FILE* in=fopen(s,"rb");if(!in)return -1;FILE* o=fopen(d,"wb");if(!o){fclose(in);return -1;}uint8_t b[8192];size_t n;while((n=fread(b,1,sizeof(b),in))>0){if(fwrite(b,1,n,o)!=n){fclose(in);fclose(o);return -1;}}fclose(in);fclose(o);return 0;}
static uint8_t* ljpg(const char* p,int* w,int* h,size_t* fb){FILE* f=fopen(p,"rb");if(!f)return NULL;fseek(f,0,SEEK_END);long s=ftell(f);fseek(f,0,SEEK_SET);if(fb)*fb=(s>0)?(size_t)s:0;
    struct jpeg_decompress_struct c;struct jpeg_error_mgr e;c.err=jpeg_std_error(&e);jpeg_create_decompress(&c);jpeg_stdio_src(&c,f);jpeg_read_header(&c,TRUE);c.out_color_space=JCS_RGB;jpeg_start_decompress(&c);
    *w=(int)c.output_width;*h=(int)c.output_height;uint8_t* rgb=(uint8_t*)malloc((size_t)(*w)*(*h)*3);
    if(rgb){while(c.output_scanline<c.output_height){JSAMPROW r=&rgb[(size_t)c.output_scanline*(*w)*3];jpeg_read_scanlines(&c,&r,1);}}
    jpeg_finish_decompress(&c);jpeg_destroy_decompress(&c);fclose(f);return rgb;}
typedef struct{int q,no_sub;}EncPol;
static size_t sjpg_mem_pol(const uint8_t* rgb,int w,int h,EncPol pol,uint8_t** outb){
    struct jpeg_compress_struct c;struct jpeg_error_mgr e;c.err=jpeg_std_error(&e);jpeg_create_compress(&c);
    unsigned char* mem=NULL;unsigned long ms=0;jpeg_mem_dest(&c,&mem,&ms);
    c.image_width=(JDIMENSION)w;c.image_height=(JDIMENSION)h;c.input_components=3;c.in_color_space=JCS_RGB;jpeg_set_defaults(&c);jpeg_set_quality(&c,pol.q,TRUE);
    if(pol.no_sub){for(int k=0;k<3;k++){c.comp_info[k].h_samp_factor=1;c.comp_info[k].v_samp_factor=1;}}
    jpeg_start_compress(&c,TRUE);while(c.next_scanline<c.image_height){JSAMPROW r=(JSAMPROW)&rgb[(size_t)c.next_scanline*w*3];jpeg_write_scanlines(&c,&r,1);}
    jpeg_finish_compress(&c);jpeg_destroy_compress(&c);*outb=(uint8_t*)mem;return (size_t)ms;}
typedef struct{uint8_t* d;size_t sz,cap;}MemBuf;
static void png_wr(png_structp p,png_bytep data,png_size_t len){MemBuf* m=(MemBuf*)png_get_io_ptr(p);if(m->sz+len>m->cap){size_t nc=m->cap?m->cap*2:65536;while(nc<m->sz+len)nc*=2;uint8_t* t=(uint8_t*)realloc(m->d,nc);if(!t)png_error(p,"oom");m->d=t;m->cap=nc;}memcpy(m->d+m->sz,data,len);m->sz+=len;}
static void png_fl(png_structp p){(void)p;}
static size_t spng_mem(const uint8_t* rgb,int w,int h,uint8_t** outb){
    *outb=NULL;png_structp p=png_create_write_struct(PNG_LIBPNG_VER_STRING,NULL,NULL,NULL);if(!p)return 0;
    png_infop in=png_create_info_struct(p);if(!in){png_destroy_write_struct(&p,NULL);return 0;}
    MemBuf m={NULL,0,0};if(setjmp(png_jmpbuf(p))){free(m.d);png_destroy_write_struct(&p,&in);return 0;}
    png_set_write_fn(p,&m,png_wr,png_fl);png_set_compression_level(p,6);png_set_filter(p,PNG_FILTER_TYPE_BASE,PNG_FILTER_SUB);
    png_set_IHDR(p,in,(png_uint_32)w,(png_uint_32)h,8,PNG_COLOR_TYPE_RGB,PNG_INTERLACE_NONE,PNG_COMPRESSION_TYPE_DEFAULT,PNG_FILTER_TYPE_DEFAULT);
    png_write_info(p,in);for(int y=0;y<h;y++){png_const_bytep r=rgb+(size_t)y*(size_t)w*3;png_write_row(p,(png_bytep)r);}
    png_write_end(p,NULL);png_destroy_write_struct(&p,&in);*outb=m.d;return m.sz;}

int main(int ac,char** av){if(ac<3){printf("usage: %s in out\n",av[0]);return 1;}
    int strict_ocr=0;for(int ai=3;ai<ac;ai++){if(!strcmp(av[ai],"--strict")||!strcmp(av[ai],"strict"))strict_ocr=1;}
    int ow=0,oh=0;size_t obytes=0;uint8_t* src=ljpg(av[1],&ow,&oh,&obytes);if(!src){fprintf(stderr,"open fail\n");return 1;}
    int orig_tok=oai_tok_exact(ow,oh);
    uint8_t* kr=(uint8_t*)malloc((size_t)oh);uint8_t* kc=(uint8_t*)malloc((size_t)ow);
    CropPlan pl=collapse_sulba_v14(src,ow,oh,kr,kc,strict_ocr);
    int out_w=ow,out_h=oh;size_t outb=obytes;int final_tok=orig_tok;const char* fmt="bypass";
    if(pl.bypass){free(src);copy_file(av[1],av[2]);}
    else{
        int cw=0,ch=0;for(int x=0;x<ow;x++)if(kc[x])cw++;for(int y=0;y<oh;y++)if(kr[y])ch++;
        uint8_t* crop=(uint8_t*)malloc((size_t)cw*ch*3);int dyy=0;
        for(int y=0;y<oh;y++){if(!kr[y])continue;int dxx=0;const uint8_t* s=&src[(size_t)y*ow*3];uint8_t* d=&crop[(size_t)dyy*cw*3];for(int x=0;x<ow;x++){if(!kc[x])continue;d[dxx*3]=s[x*3];d[dxx*3+1]=s[x*3+1];d[dxx*3+2]=s[x*3+2];dxx++;}dyy++;}
        free(src);int fw=pl.nw,fh=pl.nh;uint8_t* fin;int pure_crop=(fw==cw&&fh==ch);
        if(pure_crop)fin=crop;else{fin=(uint8_t*)malloc((size_t)fw*fh*3);resize_q16(crop,cw,ch,fin,fw,fh);free(crop);}
        uint8_t* buf=NULL;size_t sz=0;int bypass_enc=0;
        if(pure_crop){
            uint8_t* pb=NULL;size_t ps=spng_mem(fin,fw,fh,&pb);
            if(ps>0&&ps<=obytes){buf=pb;sz=ps;fmt="png";}
            else{ if(pb)free(pb);
                int q0=(pl.median_band_h<=16)?95:90;int ladder[3]={q0,88,85};
                for(int st=0;st<3;st++){ if(st>0&&ladder[st]>=ladder[st-1])continue;
                    EncPol pol={ladder[st],1};uint8_t* jb=NULL;size_t js=sjpg_mem_pol(fin,fw,fh,pol,&jb);
                    if(js>0&&js<=obytes){buf=jb;sz=js;fmt="jpeg";break;}free(jb);}
                if(!buf)bypass_enc=1;}
        } else {
            EncPol pol={80,0};uint8_t* jb=NULL;size_t js=sjpg_mem_pol(fin,fw,fh,pol,&jb);
            if(js>0&&js<=obytes){buf=jb;sz=js;fmt="jpeg";}else{free(jb);bypass_enc=1;}
        }
        free(fin);
        if(bypass_enc){copy_file(av[1],av[2]);out_w=ow;out_h=oh;outb=obytes;final_tok=orig_tok;fmt="bypass-cap";}
        else{FILE* o=fopen(av[2],"wb");fwrite(buf,1,sz,o);fclose(o);free(buf);out_w=fw;out_h=fh;outb=sz;final_tok=oai_tok_exact(fw,fh);}
    }
    free(kr);free(kc);
    printf("%dx%d->%dx%d stem=%dpx band=%dpx fmt=%s | KB %.0f->%.0f (%+d%%) | OpenAI %d->%d (%+d%%)\n",
        ow,oh,out_w,out_h,pl.median_stem_px,pl.median_band_h,fmt,(double)obytes/1024,(double)outb/1024,
        (obytes>0)?(int)(((int64_t)outb-(int64_t)obytes)*100/(int64_t)obytes):0,orig_tok,final_tok,((final_tok-orig_tok)*100)/orig_tok);
    return 0;}
