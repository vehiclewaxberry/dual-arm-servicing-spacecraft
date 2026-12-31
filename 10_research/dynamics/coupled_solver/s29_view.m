function [t,Y,P,G] = s29_view(mode,dof)
% S29_VIEW  自由漂浮基座 + 双六轴机械臂，刚体动力学计算与三维回放。
% MATLAB 命令行输入 s29_view 或直接按运行。先运行 python extract.py 生成输入表。
% s29_view('play',18)    锁定四个夹指，播放，可暂停、拖动时间、旋转视角
% s29_view('play',22)    夹指可自由滑动，驱动力为零
% s29_view('png',18)     输出末帧工况图及双臂俯视图
% s29_view('video',18)   输出 MP4，0.2 倍速，按原时间戳取帧
% [t,Y,P,G] = s29_view('check',18)   仅计算，并在原项目中逐点核对已有时程
% t(1,N) 秒；Y(45,N)=[r_C(3);Q(wxyz);q(16);v_C(3);omega(3);dq(16)]。
% P(3,23,N) 为各系原点。1 为 C，2:11 为 A 臂，12:21 为 B 臂，22:23 为工具点。
% G(3,N) 为整星质心。所有绝对位置、线速度和角速度均以惯性系分量表示。
% 坐标单位 m，角度 rad，质量 kg，惯量 kg m^2。角度变化仅在绘图时换成度。
% 数据源 vehiclewaxberry/dual-arm-servicing-spacecraft，S29-R PREDICTED
% （由 01_project/model_inputs/parameters/ 下 13 份冻结参数提取），按本仓库许可作学术验证。

if nargin<1, mode='play'; end
if nargin<2, dof=18; end
assert(ismember(dof,[18,22]),'自由度可选 18 或 22。');
assert(any(strcmp(mode,{'play','video','png','check','test'})),'未知输出模式。');
folder=fileparts(mfilename('fullpath'));
[body,D,q0,bounds] = inputs_S29();
% 工况：作业起始 SVC00，初始静止。对 A1 施加恒转矩，其余驱动均为零。
dt=0.005; t=0:dt:1; N=numel(t);
tau=zeros(16,1); tau(1)=0.05;
assert(all(abs(tau)<=bounds(:,3)),'驱动载荷超过仿真限幅。');
free=1:22;
if dof==18, free=[1:12,15:20]; end  % 删去四个速度列，夹指质量和惯量仍在系统内
m=body(:,1); c=body(:,2:4).'; J=zeros(3,3,21); R0=zeros(3,3,22);
for i=1:21
    a=body(i,5:10);
    J(:,:,i)=[a(1) a(4) a(5);a(4) a(2) a(6);a(5) a(6) a(3)];
end
for i=1:22
    R0(:,:,i)=rot([0;0;1],D(i,9))*rot([0;1;0],D(i,8))*rot([1;0;0],D(i,7));
end
Y=zeros(45,N); Y(4,1)=1; Y(8:23,1)=q0;
P=zeros(3,23,N); G=zeros(3,N); Rb=zeros(3,3,N);
res=zeros(4,N);
rhs=@(y) equation(y,tau,free,m,c,J,D,R0);
for k=1:N
    y=Y(:,k);
    assert(all(y(8:23)>=bounds(:,1)-1e-12 & y(8:23)<=bounds(:,2)+1e-12),'关节位置超限。');
    [k1,P(:,:,k),Rb(:,:,k),G(:,k),res(:,k)]=rhs(y);
    if k==N, break, end
    k2=rhs(y+0.5*dt*k1); k3=rhs(y+0.5*dt*k2); k4=rhs(y+dt*k3);
    z=y+dt*(k1+2*k2+2*k3+k4)/6;
    z(4:7)=z(4:7)/norm(z(4:7));  % 四元数仅作单位化
    Y(:,k+1)=z;
end
res(3,:)=res(3,:)-tau.'*(Y(8:23,:)-q0);
res(4,:)=vecnorm(G-G(:,1));
fprintf('S29-R / %d DOF / %d samples / dt=%.3f s\n',dof,N,dt);
fprintf('max |P|=%.3e kg m/s, |L_O|=%.3e kg m^2/s, |T-W|=%.3e J, |dG|=%.3e m\n',max(abs(res),[],2));
assert(all(max(abs(res),[],2)<1e-9),'动量或能量平衡核验未通过。');
A=[rad2deg(Y(8,:)-Y(8,1));rad2deg(Y(16,:)-Y(16,1)); ...
    1e3*vecnorm(Y(1:3,:)-Y(1:3,1));rad2deg(2*atan2(vecnorm(Y(5:7,:)),abs(Y(4,:))))];
fprintf('Final dA1, dB1 (deg), dC (mm), angle (deg): %.9f  %.9f  %.9f  %.9f\n',A(:,end));
if strcmp(mode,'check')
    ref=fullfile(folder,'results',sprintf('predicted_%ddof.csv',dof));
    if isfile(ref)
        Z=readmatrix(ref,'NumHeaderLines',1);
        orig=Z(:,[1:46 47:49 58:64]).';
        sim=[t;Y;G;A(4,:);squeeze(P(:,22,:));squeeze(P(:,23,:))];
        d=abs(sim-orig);
        fprintf('Python reference: %d rows, max |dY|=%.3e, |dG|=%.3e m, |dTCP|=%.3e m\n', ...
            N,max(d(2:46,:),[],'all'),max(d(47:49,:),[],'all'),max(d(51:56,:),[],'all'));
        assert(max(d,[],'all')<1e-10,'与已有时程不一致。');
    else
        fprintf('未提供可选的 Python 对照时程，仅检查守恒量。\n');
    end
    return
end
render_case(mode,dof,folder,t,Y,P,G,Rb,A,tau(1));
end

function [dy,p,B,G,check]=equation(y,tau,free,m,c,J,D,R0)
% u=[v_C;omega_C;dq]。令 udot=0，递推各体质心线、角速度雅可比和偏置加速度。
q=y(8:23); u=y(24:45); Q=y(4:7);
K=skew(Q(2:4)/norm(Q)); B=eye(3)+2*(Q(1)/norm(Q))*K+2*K*K;
p=zeros(3,23); p(:,1)=y(1:3); R=zeros(3,3,23); R(:,:,1)=B;
V=zeros(3,22,23); W=V; V(:,1:3,1)=eye(3); W(:,4:6,1)=eye(3);
a=zeros(3,23); alpha=a;
for i=2:23
    row=D(i-1,:); j=row(1)+1; kind=row(2); k=row(3)+1;
    d=R(:,:,j)*row(4:6).'; R(:,:,i)=R(:,:,j)*R0(:,:,i-1);
    axisLocal=row(10:12).'; s=R(:,:,i)*axisLocal;
    if kind==1
        R(:,:,i)=R(:,:,i)*rot(axisLocal,q(k));
    elseif kind==2
        d=d+s*q(k);
    end
    p(:,i)=p(:,j)+d;
    V(:,:,i)=V(:,:,j)-skew(d)*W(:,:,j); W(:,:,i)=W(:,:,j);
    Omega=skew(W(:,:,j)*u);
    a(:,i)=a(:,j)+skew(alpha(:,j))*d+Omega*(Omega*d); alpha(:,i)=alpha(:,j);
    if kind==1
        W(:,6+k,i)=W(:,6+k,i)+s;
        alpha(:,i)=alpha(:,i)+(Omega*s)*u(6+k);
    elseif kind==2
        V(:,6+k,i)=V(:,6+k,i)+s;
        a(:,i)=a(:,i)+2*(Omega*s)*u(6+k);
    end
end
% 对 21 个有质量的刚体求和。末端两个工具坐标系没有独立质量。
H=zeros(22); h=zeros(22,1);
G=zeros(3,1); L=G; lin=G; T=0;
for i=1:21
    d=R(:,:,i)*c(:,i); x=p(:,i)+d;
    Jw=W(:,:,i); Jv=V(:,:,i)-skew(d)*Jw;
    w=Jw*u; Omega=skew(w); II=R(:,:,i)*J(:,:,i)*R(:,:,i).';
    ac=a(:,i)+skew(alpha(:,i))*d+Omega*(Omega*d);
    H=H+m(i)*(Jv.'*Jv)+Jw.'*II*Jw;
    h=h+m(i)*Jv.'*ac+Jw.'*(II*alpha(:,i)+Omega*(II*w));
    if nargout>1
        v=Jv*u; mv=m(i)*v; iw=II*w;
        G=G+m(i)*x; lin=lin+mv; L=L+skew(x)*mv+iw; T=T+0.5*(v.'*mv+w.'*iw);
    end
end
G=G/sum(m); check=[norm(lin);norm(L);T;0];
F=[zeros(6,1);tau]-h; du=zeros(22,1); du(free)=H(free,free)\F(free);
dq=0.5*[-u(4:6).'*Q(2:4);Q(1)*u(4:6)+skew(u(4:6))*Q(2:4)];
dy=[u(1:3);dq;u(7:22);du];
end

function M=skew(v)
M=[0 -v(3) v(2);v(3) 0 -v(1);-v(2) v(1) 0];
end

function R=rot(s,q)
S=skew(s); R=eye(3)+sin(q)*S+(1-cos(q))*S*S;
end

function render_case(mode,dof,folder,t,Y,P,G,Rb,A,torque)
% 用各体坐标系原点绘图。透明立方体是 0.4 m 主舱包络，灰线只表达固定连接。
% 全部采用惯性坐标系的等比例位置，虚线为初始构形。曲线直接取积分结果。
blue=[.03 .38 .69]; orange=[.84 .32 .075]; ink=[.085 .155 .235];
green=[.035 .48 .42]; purple=[.41 .30 .64]; grey=[.36 .44 .52];
white=[1 1 1]; color=[blue;orange;green;purple]; font='Microsoft YaHei';
N=numel(t); frame=1; running=false; isplay=strcmp(mode,'play');
out=fullfile(folder,sprintf('S29_%dDOF',dof));
state='夹指锁定'; if dof==22, state='夹指自由'; end
f=figure('Color',white,'Name','S29-R  |  漂浮基座与双臂','NumberTitle','off',...
    'Units','pixels','Position',[40 60 1440 860],'Visible','off','MenuBar','none',...
    'ToolBar','none','Renderer','opengl','PaperPositionMode','auto','InvertHardcopy','off');
set(f,'DefaultAxesFontName',font,'DefaultTextFontName',font,'DefaultAxesFontSize',11,...
    'DefaultTextInterpreter','none','DefaultAxesTickLabelInterpreter','none');
if isplay || strcmp(mode,'test')
    set(f,'ToolBar','figure');
    scr=get(groot,'ScreenSize'); wt=min(1440,min(scr(3)*0.94,(scr(4)-170)*1440/860));
    wt=max(900,wt);
    if strcmp(mode,'test'), wt=1000; end
    set(f,'Position',[30 55 wt wt*860/1440]);
    movegui(f,'center');
end
caption(f,[.035 .916 .77 .070],'自由漂浮基座与双机械臂的耦合响应',20,ink,'bold');
caption(f,[.036 .873 .84 .045],sprintf('S29-R    /    %d 自由度    /    %s       A1 恒力矩 %.2f N·m，其余驱动为零       无外载',dof,state,torque),11.5,grey,'normal');
timeText=caption(f,[.78 .92 .188 .062],'t = 0.000 s',17,ink,'bold');
set(timeText,'HorizontalAlignment','right','FontName','Arial');
if strcmp(mode,'video')
    w=caption(f,[.78 .875 .188 .04],'回放速度  0.2×',11,grey,'normal');
    set(w,'HorizontalAlignment','right');
end
rule(f,[.036 .968],[.856 .856]); rule(f,[.620 .620],[.12 .822]);
% 左侧等比例三维图
ax=axes('Parent',f,'Position',[.012 .127 .595 .68],'Color','none');
hold(ax,'on'); axis(ax,'equal'); axis(ax,'vis3d'); axis(ax,'off');
view(ax,62,60); camproj(ax,'orthographic'); ax.Clipping='off'; ax.SortMethod='childorder';
xlim(ax,[-.02 .965]); ylim(ax,[-.23 .63]); zlim(ax,[-.035 .56]);
camtarget(ax,[.463 .177 .225]); camva(ax,8.5);
% 浅灰参考网格位于惯性坐标系 Z=0，不施加任何支承约束。
for z=-.1:.1:.5
    plot3(ax,[0 .8],[z z],[0 0],'-','Color',[.903 .93 .95],'LineWidth',.55);
end
for z=0:.1:.8
    plot3(ax,[z z],[-.1 .5],[0 0],'-','Color',[.903 .93 .95],'LineWidth',.55);
end
V0=.4*[0 0 0;1 0 0;1 1 0;0 1 0;0 0 1;1 0 1;1 1 1;0 1 1].';
faces=[1 2 3 4;5 6 7 8;1 2 6 5;2 3 7 6;3 4 8 7;4 1 5 8];
bus=patch(ax,'Vertices',V0.','Faces',faces,'FaceColor',[.68 .8 .9], ...
    'FaceAlpha',.20,'EdgeColor',[.35 .46 .575],'LineWidth',1.12);
mount=path3(ax,grey,2.8,'-');
traceA=path3(ax,blue,1.8,'-'); traceB=path3(ax,orange,1.8,'-');
link=gobjects(2,1); joints=link; roots=link; hands=link; tcp=link;
labels=gobjects(2,3); shadow=link;
for j=1:2
    d=10*(j-1); co=color(j,:);
    shadow(j)=path3(ax,[.59 .65 .71],1.6,'--');
    set3(shadow(j),P(:,(2:9)+d,1));
    link(j)=path3(ax,co,3.9,'-');
    joints(j)=dot3(ax,'o',8.4,co,white,1.9);
    roots(j)=dot3(ax,'s',8.0,ink,white,1.5);
    hands(j)=path3(ax,co,2.3,'-');
    tcp(j)=dot3(ax,'d',9.0,white,co,1.2);
    for u=1:3
        labels(j,u)=tag3(ax,' ',co,11.4);
    end
end
% 标记基座原点、整星质心和主舱
Cmark=dot3(ax,'o',6.8,white,ink,1.2);
Gmark=dot3(ax,'p',13.5,white,green,1.15);
Clabel=tag3(ax,'C',ink,11.5); Glabel=tag3(ax,'G',green,11.5);
baseLabel=tag3(ax,'漂浮基座',ink,12);
% 平移至图左下的惯性系方向标，不跟随基座。
anchor=[.435;-.40;.046]; isplan=false;
arrows=gobjects(3,1); axisText=arrows;
dirs=eye(3); xyz='XYZ';
for j=1:3
    a=.115*dirs(:,j);
    arrows(j)=quiver3(ax,anchor(1),anchor(2),anchor(3),a(1),a(2),a(3),0,'Color',ink,'LineWidth',1.3,'MaxHeadSize',.5);
    ptxt=anchor+.15*dirs(:,j);
    axisText(j)=text(ax,ptxt(1),ptxt(2),ptxt(3),xyz(j),'Color',ink,'FontSize',10,'FontName','Arial',...
        'FontWeight','bold','HorizontalAlignment','center');
end
caption(f,[.036 .793 .4 .044],'惯性系下的刚体简图',13.5,ink,'bold');
caption(f,[.339 .793 .14 .044],'A 臂   ·   A1 驱动',11.6,blue,'bold');
caption(f,[.461 .793 .148 .044],'B 臂   ·   被动响应',11.6,orange,'bold');
caption(f,[.036 .107 .574 .046],'C   基座原点      G   整星质心      ○   转动关节      ◆   工具中心      ┄   初始构形',10.5,grey,'normal');
% 右侧三幅同时间轴的曲线。数值光标与左图使用同一个采样序号。
pan=gobjects(3,1); lineT=pan; dotT=gobjects(4,1); numText=dotT;
bottom=[.628 .394 .16]; h=.135; left=.691; width=.268;
heads={'关节转角增量  (°)','基座原点位移模  (mm)','基座姿态偏角  (°)'};
grp=[1 1 2 3];
for j=1:3
    pan(j)=axes('Parent',f,'Position',[left bottom(j) width h],'Color',white);
    b=pan(j); hold(b,'on'); b.Box='off'; b.TickDir='out'; b.FontName='Arial'; b.FontSize=10;
    b.XColor=grey; b.YColor=grey; b.GridColor=[.55 .63 .7]; b.GridAlpha=.24;
    b.XGrid='on'; b.YGrid='on'; b.XLim=[t(1) t(end)]; b.XTick=0:.2:1;
    if j==1
        yline(b,0,'-','Color',[.70 .75 .8],'LineWidth',.7);
        b.YLim=[-2.3 6.4]; b.YTick=-2:2:6;
    elseif j==2
        b.YLim=[0 3.6]; b.YTick=0:1:3;
    else
        b.YLim=[0 .74]; b.YTick=0:.2:.6;
    end
    if j~=3, b.XTickLabel=[]; else, xlabel(b,'时间  (s)','FontName',font,'FontSize',10.8,'Color',ink); end
    caption(f,[.646 bottom(j)+h+.017 .208 .048],heads{j},11.8,ink,'bold');
    lineT(j)=plot(b,[0 0],b.YLim,'-','LineWidth',1,'Color',[.47 .53 .6]);
end
for j=1:4
    b=pan(grp(j)); co=color(j,:);
    plot(b,t,A(j,:),'Color',.70*white+.30*co,'LineWidth',1.7);
    curve(j)=plot(b,t(1),A(j,1),'-','Color',co,'LineWidth',2.1);
    dotT(j)=plot(b,t(1),A(j,1),'o','Color',white,'MarkerFaceColor',co,'MarkerSize',7.4,'LineWidth',1);
    pnum=[.838 bottom(grp(j))+h+.017 .128 .048];
    if j==1, pnum(1)=.791; pnum(3)=.086; elseif j==2, pnum(1)=.877; pnum(3)=.091; end
    numText(j)=caption(f,pnum,'',11.3,co,'bold');
    set(numText(j),'HorizontalAlignment','right','FontName','Arial');
end
rule(f,[.036 .968],[.083 .083]);
if isplay || strcmp(mode,'test')
    toggle=uicontrol(f,'Style','pushbutton','Units','normalized','Position',[.037 .016 .086 .05],...
        'String','播放','FontName',font,'FontSize',11,'Callback',@playback);
    slider=uicontrol(f,'Style','slider','Units','normalized','Position',[.14 .026 .46 .031],...
        'Min',1,'Max',N,'Value',1,'SliderStep',[1/(N-1) 10/(N-1)],'Callback',@scrub);
    uicontrol(f,'Style','pushbutton','Units','normalized','Position',[.636 .016 .09 .05],...
        'String','三维视角','FontName',font,'FontSize',10.5,'Callback',@oblique);
    uicontrol(f,'Style','pushbutton','Units','normalized','Position',[.737 .016 .086 .05],...
        'String','俯视','FontName',font,'FontSize',10.5,'Callback',@topview);
    speed=uicontrol(f,'Style','popupmenu','String',{'0.2 倍速','0.5 倍速','1 倍速'},...
        'Units','normalized','Position',[.851 .016 .11 .05],'Value',1,'FontName',font,'FontSize',10.5);
    if wt<1440
        % 小屏幕下，同步缩放标注、标题和控制按钮。
        txt=findall(f,'-property','FontSize');
        sizes=get(txt,'FontSize');
        for j=1:numel(txt)
            set(txt(j),'FontSize',sizes{j}*wt/1440);
        end
    end
else
    caption(f,[.036 .012 .93 .063],'SVC00 静止起步    /    时间步长 0.005 s    /    网格间距 0.1 m    /    位移与转角均未放大',10.9,grey,'normal');
end

if strcmp(mode,'png')
    paint(N); drawnow; print(f,[out '.png'],'-dpng','-painters','-r125');
    close(f);
    plan_view(out,P(:,:,1),G(:,1));
elseif strcmp(mode,'video')
    paint(1); drawnow;
    movie=VideoWriter([out '.mp4'],'MPEG-4'); movie.FrameRate=20; movie.Quality=96; open(movie);
    try
        for k=1:2:N
            paint(k); drawnow;
            im=print(f,'-RGBImage','-painters','-r0');
            im=im(1:2*floor(end/2),1:2*floor(size(im,2)/2),:);
            writeVideo(movie,im);
            if mod(k-1,40)==0, fprintf('frame %d / %d\n',k,N); end
        end
        for k=1:19, writeVideo(movie,im); end  % 保持末帧，物理时刻仍是 1 s
        close(movie);
    catch ME
        close(movie); rethrow(ME);
    end
    close(f);
elseif strcmp(mode,'test')
    paint(1); set(slider,'Value',87); scrub(slider,[]); assert(frame==87);
    topview([],[]); oblique([],[]); paint(N); set(speed,'Value',3); playback([],[]);
    assert(frame==N && ~running); close(f);
else
    paint(1); set(f,'Visible','on'); drawnow; playback([],[]);
end

    function paint(k)
        frame=k; xyz0=Y(1:3,k); B=Rb(:,:,k); p=P(:,:,k);
        set(bus,'Vertices',(xyz0+B*V0).');
        fixes=xyz0+B*[.4 .4;0 .4;P(3,2,1) P(3,12,1)];
        set3(mount,[fixes(:,1) p(:,2) nan(3,1) p(:,12) fixes(:,2)]);
        set3(Cmark,xyz0); set3(Gmark,G(:,k));
        set(Clabel,'Position',xyz0+[-.025;-.037;0]);
        set(Glabel,'Position',G(:,k)+[.026;.024;-.014]);
        set(baseLabel,'Position',xyz0+B*[.145;.176;.407]);
        for jj=1:2
            off=10*(jj-1); side=2*jj-3;
            set3(link(jj),p(:,(2:9)+off)); set3(roots(jj),p(:,2+off));
            set3(joints(jj),p(:,(3:8)+off));
            set3(hands(jj),p(:,[10 9 11]+off)); set3(tcp(jj),p(:,21+jj));
            if jj==1, prefix='A'; else, prefix='B'; end
            set(labels(jj,1),'String',[prefix '1'],'Position',p(:,3+off)+[0;side*.062;.024]);
            set(labels(jj,2),'String',[prefix '3'],'Position',p(:,5+off)+[.057;side*.018;0]);
            if isplan, offset=[-.075;0;0]; else, offset=[-.03;0;.088]; end
            set(labels(jj,3),'String',['TCP ' prefix],'Position',p(:,21+jj)+offset);
        end
        set3(traceA,reshape(P(:,22,1:k),3,k)); set3(traceB,reshape(P(:,23,1:k),3,k));
        set(timeText,'String',sprintf('t = %.3f s',t(k)));
        for jj=1:3, set(lineT(jj),'XData',[t(k) t(k)]); end
        for jj=1:4
            set(curve(jj),'XData',t(1:k),'YData',A(jj,1:k));
            set(dotT(jj),'XData',t(k),'YData',A(jj,k));
        end
        set(numText(1),'String',sprintf('A1  %+.2f',A(1,k)));
        set(numText(2),'String',sprintf('B1  %+.2f',A(2,k)));
        set(numText(3),'String',sprintf('%.3f mm',A(3,k)));
        set(numText(4),'String',sprintf('%.3f°',A(4,k)));
        if isplay || strcmp(mode,'test'), set(slider,'Value',k); end
    end

    function scrub(src,~)
        running=false; set(toggle,'String','播放'); paint(round(get(src,'Value'))); drawnow;
    end

    function playback(~,~)
        if running, running=false; set(toggle,'String','播放'); return, end
        if frame==N, paint(1); end
        running=true; set(toggle,'String','暂停'); rates=[.2 .5 1];
        clock=tic; tm=t(frame);
        while isgraphics(f) && running && frame<N
            elapsed=toc(clock); clock=tic;
            tm=tm+elapsed*rates(get(speed,'Value'));
            idx=min(N,1+floor(tm/(t(2)-t(1))));
            if idx~=frame, paint(idx); end
            drawnow; pause(.007);
        end
        running=false;
        if isgraphics(f)
            if frame==N, set(toggle,'String','重播'); else, set(toggle,'String','播放'); end
        end
    end

    function topview(~,~)
        isplan=true; view(ax,0,90); camtarget(ax,[.46 .2 .22]); camva(ax,7.8);
        place_axes([-.085;-.155;.046],'off'); paint(frame);
    end

    function oblique(~,~)
        isplan=false; view(ax,62,60); camtarget(ax,[.463 .177 .225]); camva(ax,8.5);
        place_axes(anchor,'on'); paint(frame);
    end

    function place_axes(o,visibleZ)
        for ii=1:3
            set(arrows(ii),'XData',o(1),'YData',o(2),'ZData',o(3));
            set(axisText(ii),'Position',o+.15*dirs(:,ii));
        end
        set(arrows(3),'Visible',visibleZ); set(axisText(3),'Visible',visibleZ);
    end
end

function h=caption(f,rect,s,sz,c,weight)
h=annotation(f,'textbox',rect,'String',s,'FontName','Microsoft YaHei','FontSize',sz,...
    'Color',c,'FontWeight',weight,'LineStyle','none','Interpreter','none',...
    'FitBoxToText','off','VerticalAlignment','middle','Margin',0);
end

function rule(f,x,y)
annotation(f,'line',x,y,'LineWidth',.8,'Color',[.82 .86 .89]);
end

function h=path3(ax,c,w,style)
h=plot3(ax,nan,nan,nan,'Color',c,'LineWidth',w,'LineStyle',style,'Clipping','off');
end

function h=dot3(ax,mark,sz,edge,face,w)
h=plot3(ax,nan,nan,nan,'LineStyle','none','Marker',mark,'MarkerSize',sz,...
    'MarkerFaceColor',face,'MarkerEdgeColor',edge,'LineWidth',w,'Clipping','off');
end

function set3(h,X)
set(h,'XData',X(1,:),'YData',X(2,:),'ZData',X(3,:));
end

function h=tag3(ax,s,c,sz)
h=text(ax,0,0,0,s,'Color',c,'FontSize',sz,'FontWeight','bold',...
    'HorizontalAlignment','center','VerticalAlignment','middle','Clipping','off');
end

function plan_view(out,p,g)
% 起始时刻的惯性系 XY 正投影。只画到第六关节，避免垂直腕部投影与 TCP 重合。
ink=[.085 .155 .235]; grey=[.34 .42 .51]; arms=[.03 .38 .69;.84 .32 .075];
font='Microsoft YaHei'; green=[.035 .48 .42];
f=figure('Color','w','Units','pixels','Position',[50 60 1080 980], ...
    'Visible','off','PaperPositionMode','auto','InvertHardcopy','off','MenuBar','none','ToolBar','none');
caption(f,[.06 .92 .88 .067],'双臂安装位置与转动关节编号',18,ink,'bold');
caption(f,[.06 .877 .9 .046],'SVC00 初始构型    /    惯性系 XY 正投影    /    连杆绘至第六关节',11.5,grey,'normal');
rule(f,[.06 .95],[.867 .867]);
ax=axes('Parent',f,'Position',[.105 .14 .835 .696],'Color','w',...
    'FontName','Arial','FontSize',11,'XColor',grey,'YColor',grey,'TickDir','out');
hold(ax,'on'); axis(ax,'equal'); xlim(ax,[-.09 .974]); ylim(ax,[-.26 .66]);
xticks(ax,0:.1:.9); yticks(ax,-.2:.1:.6);
ax.GridColor=[.55 .63 .7]; ax.GridAlpha=.19; grid(ax,'on'); box(ax,'off');
xlabel(ax,'X  (m)'); ylabel(ax,'Y  (m)');
patch(ax,[0 .4 .4 0],[0 0 .4 .4],[.91 .95 .985],'EdgeColor',grey,'LineWidth',1.6);
text(ax,.2,.248,'漂浮基座','FontName',font,'Color',ink,'HorizontalAlignment','center','FontSize',15,'FontWeight','bold');
text(ax,.2,.20,'400 × 400 mm','FontName','Arial','Color',grey,'HorizontalAlignment','center','FontSize',11);
plot(ax,0,0,'o','Color',ink,'MarkerFaceColor',ink,'MarkerSize',6);
text(ax,-.023,-.021,'C','Color',ink,'FontSize',12,'FontWeight','bold');
plot(ax,g(1),g(2),'p','Color',green,'MarkerFaceColor',green,'MarkerSize',12);
text(ax,g(1)+.015,g(2)+.018,'G','Color',green,'FontSize',12,'FontWeight','bold');
% 跨距从两个安装点直接求出，标注线及延长线不属于运动链。
X=.448; ya=p(2,2); yb=p(2,12);
plot(ax,[X X],[ya yb],'-','Color',grey,'LineWidth',1.05);
for j=1:2
    k=2+10*(j-1); col=arms(j,:); name=char(64+j);
    plot(ax,[X-.013 p(1,k)],[p(2,k) p(2,k)],'-','Color',grey,'LineWidth',.9);
    plot(ax,[X-.008 X+.008],[p(2,k)-.009 p(2,k)+.009],'-','Color',grey,'LineWidth',1.5);
    plot(ax,[.4 p(1,k)],[.4*(j-1) p(2,k)],'-','Color',grey,'LineWidth',2.8);
    plot(ax,p(1,k:k+6),p(2,k:k+6),'-','Color',col,'LineWidth',3.7);
    plot(ax,p(1,k),p(2,k),'s','MarkerFaceColor','w','MarkerEdgeColor',ink,'LineWidth',1.55,'MarkerSize',8);
    plot(ax,p(1,k+(1:6)),p(2,k+(1:6)),'o','MarkerFaceColor','w','MarkerEdgeColor',col,'LineWidth',1.9,'MarkerSize',9);
    % 标签偏移仅用于排版，取点始终使用原坐标。
    if j==1
        label=[.557 -.206;.665 -.215;.924 -.109;.756 .104;.607 .157;.577 .045];
    else
        label=[.557 .600;.657 .618;.921 .537;.740 .335;.607 .272;.577 .392];
    end
    for z=1:6
        u=p(1:2,k+z).'; d=label(z,:)-u;
        v=u+.20*d; w=u+.66*d;
        plot(ax,[v(1) w(1)],[v(2) w(2)],'Color',.6*col+.4,'LineWidth',.85);
        text(ax,label(z,1),label(z,2),sprintf('%s%d',name,z),'HorizontalAlignment','center',...
            'FontName','Arial','FontSize',12,'FontWeight','bold','Color',col);
    end
    text(ax,.512,p(2,k)-(2*j-3)*.053,[name ' 臂根'],'Color',ink,'FontSize',10.8,...
        'FontName',font,'HorizontalAlignment','left');
end
text(ax,X,(ya+yb)/2,sprintf('%.3f mm',1000*abs(yb-ya)), ...
    'Rotation',90,'HorizontalAlignment','center','VerticalAlignment','middle',...
    'BackgroundColor','w','Color',grey,'FontName','Arial','FontSize',11.5,'Margin',4);
rule(f,[.06 .95],[.068 .068]);
caption(f,[.06 .012 .88 .048],'C  基座原点       G  整星质心       □  固定安装点       ○  转动关节       灰色实线表示固定连接',10.5,grey,'normal');
print(f,[out '_plan.png'],'-dpng','-painters','-r125'); close(f);
end

function [body,D,q0,bounds]=inputs_S29()
% Tables are generated locally from the enclosing repository by extract.py.
d=fullfile(fileparts(mfilename('fullpath')),'data');
m=readmatrix(fullfile(d,'predicted.csv'),'NumHeaderLines',1,'Delimiter',',','OutputType','double');
j=readmatrix(fullfile(d,'joints.csv'),'NumHeaderLines',1,'Delimiter',',','OutputType','double');
k=readmatrix(fullfile(d,'keyframes.csv'),'NumHeaderLines',1,'Delimiter',',','OutputType','double');
body=m(:,3:12);
D=j(:,4:15);
bounds=j(j(:,5)~=0,16:18);
q0=k(2,2:17).';
assert(isequal(size(body),[21 10]) && isequal(size(D),[22 12]) && ...
    isequal(size(bounds),[16 3]) && all(isfinite([body(:);D(:);bounds(:);q0])));
end
