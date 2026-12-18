# Plot the three synthetic image comparisons and compute paired tests across all 15 replicates.
suppressPackageStartupMessages({library(ggplot2)})
args=commandArgs(trailingOnly=TRUE)
root=if(length(args)) args[1] else "."
data_dir=root
out=if(length(args)>1)args[2] else file.path(root,"figures")
dir.create(out,recursive=TRUE,showWarnings=FALSE)
draw=function(p,file,w,h){
 path=file.path(out,paste0(file,".pdf"))
 if(file=="synthetic15_gamma"){
  ggsave(path,p,width=w,height=h,bg="white",device=cairo_pdf,
         symbolfamily=grDevices::cairoSymbolFont("STIX Two Math",usePUA=FALSE))
 } else ggsave(path,p,width=w,height=h,bg="white",device=cairo_pdf)
}
d=read.csv(file.path(data_dir,"estimates.csv"))
d$lmin=d$lambda_min
d$method=unname(c(gibbs="Gibbs",em="EM",paem="PaEM",oracle="G")[d$method])
cn=paste0("gamma",c(12,13,14,23,24,34))
truth=unique(d[d$method=="G",cn]); stopifnot(nrow(truth)==1,all(table(d$rep,d$method)==1),setequal(d$rep,110:124))
ev=apply(d[cn],1,function(g){mat=diag(4);mat[lower.tri(mat)]=g;mat[upper.tri(mat)]=t(mat)[upper.tri(mat)];min(eigen(mat,symmetric=T,only.values=T)$values)})
stopifnot(max(abs(ev-d$lmin))<1e-10)
v0=unique(d$lmin[d$method=="G"])
d=subset(d,method!="G")
estim=c("Gibbs","EM","PaEM")
mods=c("Empirical","PaEM","Oracle")
d$method=factor(d$method,levels=estim)
col=c(Gibbs="#4C78A8",EM="#AF8BC3",PaEM="#EDAA46",Empirical="#4C78A8",Oracle="#AF8BC3")
style=theme_bw(base_size=10,base_family="Helvetica")+
 theme(panel.grid.minor=element_blank(),panel.grid.major.x=element_blank(),
       panel.grid.major.y=element_line(linewidth=.22,colour="#DEDFE3"),
       panel.border=element_rect(colour="grey35",linewidth=.36),
       axis.text=element_text(colour="grey12",size=9),axis.ticks=element_line(linewidth=.26),
       axis.title.y=element_text(size=10,margin=margin(r=5)),
       plot.title=element_text(face="bold",size=10,hjust=0,margin=margin(b=4)),
       legend.position="bottom",legend.title=element_blank(),
       legend.key.width=unit(15,"pt"),legend.key.height=unit(11,"pt"),legend.text=element_text(size=9),
       legend.spacing.x=unit(5,"pt"),legend.margin=margin(0,0,0,0),legend.box.spacing=unit(5,"pt"),
       plot.margin=margin(4,4,4,4))
box=function(w=.75)geom_boxplot(width=w,coef=Inf,outlier.shape=NA,linewidth=.26,median.linewidth=.3,colour="#24252A")
verify=function(p,i,k){
 z=ggplot_build(p)$data[[i]]
 stopifnot(nrow(z)==k,all(z$ymin<=z$lower),all(z$lower<=z$middle),all(z$middle<=z$upper),all(z$upper<=z$ymax))
}
refs <- data.frame(pos=1:6,truth=as.numeric(truth),line="True value")
methods <- c("Gibbs","EM","PaEM")
d <- d[d$method %in% methods,]
df <- do.call(rbind,lapply(1:6,function(i) data.frame(
  pos=i,rep=d$rep,method=factor(d$method,levels=methods),value=d[[cn[i]]])))
stopifnot(nrow(df)==270L, all(is.finite(df$value)),all(table(df$pos,df$method)==15L))
ticks <- sort(unique(c(refs$truth,.40,.70,1)))
p <- ggplot(df,aes(pos,value,fill=method,group=interaction(method,pos))) +
  geom_boxplot(position=position_dodge(width=.76),width=.70,linewidth=.19,coef=Inf,
               outlier.shape=NA,median.linewidth=.17) +
  geom_segment(data=refs,inherit.aes=FALSE,
    aes(x=pos-.425,xend=pos+.425,y=truth,yend=truth,linetype=line),
    colour="#AB342A",linewidth=.46,show.legend=NA) +
  scale_x_continuous(breaks=1:6,labels=expression(gamma[12], gamma[13], gamma[14], gamma[23], gamma[24], gamma[34]),
                     limits=c(.49,6.51),expand=c(0,0)) +
  scale_y_continuous(breaks=ticks,labels=ifelse(ticks %in% refs$truth,
                       sprintf("<span style='color:#AB342A'><b>%.2f</b></span>", ticks),
                       sprintf("%.2f",ticks)),
                     expand=expansion(add=c(0,0))) +
  coord_cartesian(ylim=c(.10,1.02)) +
  scale_fill_manual(values=col,breaks=methods) +
  scale_linetype_manual(values=c("True value"="dashed")) +
  labs(x=NULL,y=expression(hat(gamma)[italic(j)*italic(k)]),fill=NULL,linetype=NULL) +
  guides(fill=guide_legend(order=1,nrow=1),linetype=guide_legend(order=2)) +
  theme_bw(base_size=10,base_family="Helvetica") +
  theme(panel.background=element_rect(fill="white",colour=NA),
        panel.grid.major.y=element_line(colour="grey82",linewidth=.2),
        panel.grid.minor=element_blank(),panel.grid.major.x=element_blank(),
        axis.text.x=element_text(size=12,colour="grey15",family="STIX Two Text",margin=margin(t=4)),
        axis.text.y=ggtext::element_markdown(size=9,colour="grey20",margin=margin(r=3)),
        axis.title.y=element_text(size=12,family="STIX Two Text",margin=margin(r=6)),
        legend.position="bottom",legend.box="horizontal",
        legend.spacing.x=unit(8,"pt"),legend.key.height=unit(12,"pt"),
        legend.key.width=unit(18,"pt"),legend.text=element_text(size=9),
        legend.margin=margin(0,0,0,0),legend.box.spacing=unit(6,"pt"),
        plot.margin=margin(4,5,4,3))
b <- ggplot_build(p)$data
stopifnot(nrow(b[[1]])==18L,nrow(b[[2]])==6L,all(b[[2]]$y==refs$truth))
for(i in seq_len(6)){
  boxes <- subset(b[[1]],abs(x-i)<.45)
  boxes <- boxes[order(boxes$x),]
  for(k in 1:3){
    q <- quantile(df$value[df$pos==i & df$method==methods[k]],c(.25,.5,.75))
    stopifnot(max(abs(q-as.numeric(boxes[k,c("lower","middle","upper")])))<1e-10)
  }
}
print(round(tapply(df$value,list(df$method,df$pos),mean),3))
draw(p,"synthetic15_gamma",6.35,3.82)
la=ggplot(d,aes(method,lmin,fill=method))+
 geom_hline(yintercept=v0,colour="grey35",linewidth=.41)+
 geom_hline(yintercept=.01,colour="#AB342A",linetype="dashed",linewidth=.43)+
 geom_boxplot(aes(linewidth=method),width=.44,coef=Inf,outlier.shape=NA,median.linewidth=.12,show.legend=FALSE)+
 scale_linewidth_manual(values=c(Gibbs=.2,EM=.2,PaEM=.085),guide="none")+
 scale_fill_manual(values=col)+
 scale_y_continuous(breaks=c(.01,.05,.10,.15),labels=scales::label_number(accuracy=.01),expand=c(0,0))+
 coord_cartesian(ylim=c(-.003,.178))+
 labs(x=NULL,y=expression(lambda[min](hat(Gamma))))+style
verify(la,3,3)
draw(la,"synthetic15_lambda_min",4.7,2.85)
plot_predictions=function(){
 a=read.csv(file.path(root,"performance.csv"))
 a=subset(a, ((method=="empirical" & decision=="marginal") |
          (method %in% c("paem","oracle") & decision=="bayes")))
 mods=c("Empirical","PaEM","Oracle")
 reps=sort(unique(a$rep))
 stopifnot(identical(reps,110:124),nrow(a)==45,all(table(a$rep,a$method)==1))
 colors=c("#627B91","#19856D","#9777AA")
 offsets=seq(-.075,.075,length.out=length(reps))
 ylabs=c(MAE="MAE",ACC="Accuracy (%)",AUC="ROC AUC")
 titles=c("Left eye","Right eye","Mean of both eyes")
 panel=function(metric,k){
   exact=metric=="ACC" && k==3
   key=if(exact) "Pair_ACC" else paste0(metric,c("_L","_R","")[k])
   vals=sapply(tolower(mods),function(m){
      x=a[a$method==m,]
      x[[key]][match(reps,x$rep)]
   })
   stopifnot(all(is.finite(vals)))
   if(metric=="ACC") vals=vals*100
   lim=range(vals)+c(-.12,.12)*max(diff(range(vals)),1e-4)
   plot(NA,xlim=c(.5,3.5),ylim=lim,axes=FALSE,xlab="",ylab=ylabs[[metric]],cex.lab=.95)
   abline(h=pretty(lim),col="#E5E8EC",lwd=.7)
   boxplot(as.data.frame(vals),add=TRUE,at=1:3,axes=FALSE,outline=FALSE,boxwex=.54,
           col=adjustcolor(colors,alpha.f=.25),border=colors,medcol="#172D39",
           medlwd=2,whisklty=1,staplewex=.5)
   for(i in seq_along(reps)) lines(1:3+offsets[i],vals[i,],col="#8995A575",lwd=.8)
   for(j in 1:3) points(j+offsets,vals[,j],pch=21,bg=colors[j],col="white",cex=.8,lwd=.55)
   axis(2,las=1,col=NA,col.axis="#344553",cex.axis=.85)
   axis(1,at=1:3,labels=mods,tick=FALSE,gap.axis=0,cex.axis=1.12)
   title(if(exact) "Eye-pair exact match" else titles[k],cex.main=1.05)
 }
 path=file.path(out,"synthetic15_prediction.pdf")
 pdf(path,width=12.8,height=10.8,useDingbats=FALSE)
 tryCatch({
  par(mfrow=c(3,3),mar=c(2.7,4.8,1.8,.8),oma=c(0,0,0,0),family="sans")
  for(metric in names(ylabs)) for(k in 1:3) panel(metric,k)
 },finally=dev.off())
}
plot_predictions()
d=read.csv(file.path(root,"performance.csv"))
get_fit=function(m,rule){
 x=d[d$method==m & d$decision==rule,]
 x=x[order(x$rep),]
 stopifnot(identical(x$rep,110:124))
 for (k in c("MAE","AUC","ACC")) stopifnot(max(abs(x[[k]]-(x[[paste0(k,"_L")]]+x[[paste0(k,"_R")]])/2))<1e-12)
 x
}
e=get_fit("empirical","marginal")
p=get_fit("paem","bayes")
signed_rank=function(v){
 v=v[v!=0]
 r=rank(abs(v),ties.method="average")
 w=sum(r[v>0]); dist=0
 for(k in r)dist=c(dist,dist+k)
 c(w=w,prob=mean(abs(2*dist-sum(r))>=abs(2*w-sum(r))))
}
metrics=c("MAE_L","MAE_R","MAE","ACC_L","ACC_R","ACC","Pair_ACC","AUC_L","AUC_R","AUC")
tab=do.call(rbind,lapply(metrics,function(k){
 a=e[[k]]; b=p[[k]]
 if(grepl("ACC",k)){
  n=if(k=="ACC")6000 else 3000
  stopifnot(max(abs(c(a,b)*n-round(c(a,b)*n)))<1e-8)
  v=round(n*b)-round(n*a)
  g=v/n*100
 }else{
  v=if(grepl("MAE",k))a-b else b-a
  g=v
 }
 t=t.test(g,mu=0,alternative="two.sided")
 w=signed_rank(v)
 data.frame(metric=k,empirical=mean(a),paem=mean(b),gain=mean(g),sd=sd(g),lower=t$conf.int[1],upper=t$conf.int[2],wins=sum(g>0),ties=sum(g==0),n=length(g),t=unname(t$statistic),p_t=t$p.value,W=unname(w[1]),p_W=unname(w[2]))
}))
tab$BH_t=p.adjust(tab$p_t,method="BH")
tab$BH_W=p.adjust(tab$p_W,method="BH")
print(tab[,c("metric","gain","lower","upper","wins","ties","p_t","p_W","BH_t","BH_W")],digits=5)
write.csv(tab,file.path(out,"paem_vs_empirical.csv"),row.names=FALSE)
