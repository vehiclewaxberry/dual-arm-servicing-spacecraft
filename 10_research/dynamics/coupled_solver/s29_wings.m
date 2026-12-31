function s29_wings(mode)
% S29_WINGS  显示 wing_demo.py 所得 S29-R 展开太阳翼刚柔耦合工况。s29_wings 或 s29_wings('png')。
% 三维视图直接使用惯性系坐标（每侧 4 段：YOKE + P1 + P2 + P3，Y-Z 平面，-X 迎日）。
% 所有曲线为原时间采样值，无平滑和插值。
if nargin<1, mode='play'; end
assert(any(strcmp(mode,{'play','png','test'})));
folder=fileparts(mfilename('fullpath'));
P=readmatrix(fullfile(folder,'results','wing_scene.csv'),'NumHeaderLines',1);
Y=readmatrix(fullfile(folder,'results','wing_response.csv'),'NumHeaderLines',1);
[err,idx]=min(abs(Y(:,1)-P(:,1).'),[],1);
% 1 时间列 + (4 基座 + 8 A臂 + 8 B臂 + 2*2*17 太阳翼边点 = 88 点) * 3 = 265 列
assert(size(P,2)==265 && max(err)<1e-10 && idx(end)==size(Y,1),'时程与三维坐标不一致');
N=size(P,1); runNow=false; frame=1;
a=[.04 .35 .68]; b=[.83 .32 .076]; ink=[.08 .15 .24]; grey=[.34 .43 .53];
teal=[.0 .47 .42]; font='Microsoft YaHei';
co=[a;b]; f=figure('Color','w','Position',[50 60 1440 930],'NumberTitle','off',...
    'Name','S29-R  |  展开太阳翼刚柔耦合算例','Visible','off','MenuBar','none',...
    'ToolBar','none','PaperPositionMode','auto','InvertHardcopy','off');
set(f,'DefaultAxesFontName',font,'DefaultTextFontName',font,'DefaultTextInterpreter','none');
cap(.038,.923,.73,.06,'漂浮基座、双机械臂与 S29-R 柔性太阳翼',21,ink,'bold');
cap(.039,.876,.88,.046,'S29-R 整星构型（YOKE + P1–P3，总翼展 3.55 m）   ·   30 自由度   ·   仅 A1 施加 0.05 N·m 恒力矩   ·   三维位移未放大',12,grey,'normal');
stamp=cap(.79,.921,.17,.06,'',17,ink,'bold'); stamp.HorizontalAlignment='right';
rule(.868); rule(.406); rule(.083);
ax=axes('Parent',f,'Position',[.026 .437 .948 .391],'Color','none');
hold(ax,'on'); axis(ax,'equal'); axis(ax,'vis3d'); axis(ax,'off');
ax.SortMethod='childorder'; ax.Clipping='off'; view(ax,68,32); camproj(ax,'orthographic');
xlim(ax,[-.15 1.05]); ylim(ax,[-1.70 2.10]); zlim(ax,[-.10 .65]);
camtarget(ax,[.25 .20 .20]); camva(ax,6.2);
corners=[0 0 0;1 0 0;1 1 0;0 1 0;0 0 1;1 0 1;1 1 1;0 1 1];
faces=[1 2 3 4;5 6 7 8;1 2 6 5;2 3 7 6;3 4 8 7;4 1 5 8];
panels=gobjects(2,4); tags=gobjects(2,1); arms=tags; dots=tags; tips=tags; roots=tags; pins=tags;
for i=1:2
    for j=1:4
        if j==1
            col=.82*[1 1 1]+.18*co(i,:);
        elseif mod(j,2)==0
            col=.30*co(i,:)+.70*[1 1 1];
        else
            col=.44*co(i,:)+.56*[1 1 1];
        end
        panels(i,j)=surface(ax,nan(2,5),nan(2,5),nan(2,5),'FaceColor',col,...
            'EdgeColor',.68*co(i,:)+.32,'LineWidth',1.05,'Clipping','off');
    end
    pins(i)=plot3(ax,nan,nan,nan,'o','MarkerFaceColor','w','Color',co(i,:),'MarkerSize',5,'LineWidth',1.2);
    tags(i)=text(ax,0,0,0,'','FontWeight','bold','Color',co(i,:),'FontSize',12,'HorizontalAlignment','center');
end
bus=patch(ax,'Faces',faces,'Vertices',corners,'FaceColor',[.83 .89 .94],'FaceAlpha',.86,...
    'EdgeColor',[.35 .46 .57],'LineWidth',1.35);
label=text(ax,0,0,0,'基座','Color',ink,'FontSize',12,'FontWeight','bold','HorizontalAlignment','center');
for i=1:2
    roots(i)=plot3(ax,nan,nan,nan,'-','Color',grey,'LineWidth',2.7);
    arms(i)=plot3(ax,nan,nan,nan,'-','Color',co(i,:),'LineWidth',3.7);
    dots(i)=plot3(ax,nan,nan,nan,'o','Color',co(i,:),'MarkerFaceColor','w','MarkerSize',7.8,'LineWidth',1.75);
    tips(i)=plot3(ax,nan,nan,nan,'d','Color','w','MarkerFaceColor',co(i,:),'MarkerSize',8.6);
end
cap(.039,.805,.29,.05,'惯性系下的 S29-R 展开构型',12,ink,'bold');
cap(.039,.425,.28,.04,'每侧 YOKE + 3 块翼板（Y-Z 迎日面）',11.4,grey,'normal');
cap(.039,.446,.28,.053,'单翼保留 4 阶拍动弯曲、2 阶扭转',11.4,grey,'normal');
cap(.787,.529,.18,.038,'翼尖中心拍动挠度峰值',11.5,ink,'bold');
cap(.787,.483,.18,.041,sprintf('−Y 翼     %.1f μm',max(abs(Y(:,2)))),12,a,'bold');
cap(.787,.441,.18,.041,sprintf('+Y 翼     %.1f μm',max(abs(Y(:,3)))),12,b,'bold');
heads={'翼尖面外拍动挠度  (μm)','翼尖扭转角  (μrad)','相对锁翼模型的基座姿态差  (μrad)'};
colors=[a;b;a;b;teal]; gridPos=[.073 .387 .7];
curs=gobjects(3,1); marks=gobjects(5,1);
for j=1:3
    left=gridPos(j);
    cap(left-.032,.342,.306,.05,heads{j},12.3,ink,'bold');
    aa=axes('Parent',f,'Position',[left .154 .256 .17],'FontSize',10.7,'FontName','Arial',...
        'XColor',grey,'YColor',grey,'TickDir','out','Box','off','GridAlpha',.15,'GridColor',grey);
    hold(aa,'on'); grid(aa,'on'); xlim(aa,[0 1]); xticks(aa,0:.2:1);
    cols=(2*j-1):min(2*j,5); vals=Y(:,1+cols);
    lo=min(vals,[],'all'); hi=max(vals,[],'all'); pad=max((hi-lo)*.10,1e-12);
    ylim(aa,[lo-pad hi+pad]);
    xlabel(aa,'时间  (s)','FontName',font,'FontSize',10.5);
    for z=cols
        plot(aa,Y(:,1),Y(:,1+z),'LineWidth',1.65,'Color',colors(z,:));
    end
    curs(j)=plot(aa,[0 0],aa.YLim,'-','Color',[.55 .61 .67],'LineWidth',1.0);
    for z=cols
        marks(z)=plot(aa,0,0,'o','MarkerSize',6.5,'MarkerFaceColor',colors(z,:),'Color','w');
    end
end
if strcmp(mode,'png')
    cap(.039,.014,.94,.055,'S29-R 几何质量 + 工程候选刚度（未实测标定）   /   拍动挠度沿机体 +X，扭转角以各翼外展向为正   /   姿态差取两模型相对转角',11.3,grey,'normal');
    paint(N); drawnow; print(f,fullfile(folder,'S29_wings.png'),'-dpng','-painters','-r115'); close(f);
    return
end
toggle=uicontrol(f,'Style','pushbutton','Units','normalized','Position',[.04 .015 .08 .05],...
    'FontName',font,'FontSize',11,'Callback',@playback,'String','播放');
slider=uicontrol(f,'Style','slider','Units','normalized','Position',[.14 .025 .45 .029],...
    'Min',1,'Max',N,'Value',1,'SliderStep',[1 10]/(N-1),'Callback',@seek);
cap(.63,.011,.35,.06,'0.2 倍速   /   刚度取工程候选包络，非实测标定',11,grey,'normal');
if strcmp(mode,'test')
    paint(1); slider.Value=67; seek(slider,[]); assert(frame==67);
    playback([],[]); assert(frame==N); close(f); return
end
scr=get(groot,'ScreenSize');
sz=min([1 .94*scr(3)/1440 (scr(4)-140)/930]); sz=max(sz,.62);
set(f,'Position',[15 45 1440*sz 930*sz],'ToolBar','figure');
obj=findall(f,'-property','FontSize'); sizes=get(obj,'FontSize');
for j=1:numel(obj), set(obj(j),'FontSize',sizes{j}*sz); end
movegui(f,'center'); paint(1); set(f,'Visible','on'); drawnow; playback([],[]);
    function paint(k)
        frame=k; t=P(k,1);
        p=reshape(P(k,2:end),3,[]); C=p(:,1); R=(p(:,2:4)-C)/.4;
        bus.Vertices=(C+.4*R*corners.').';
        label.Position=C+R*[.20;.20;.46];
        for ii=1:2
            off=20+34*(ii-1); side=2*ii-3;
            L=p(:,off+(1:17)); U=p(:,off+(18:34));
            mid=(L+U)/2;
            for jj=1:4
                ix=4*(jj-1)+(1:5);
                set(panels(ii,jj),'XData',[L(1,ix);U(1,ix)],'YData',[L(2,ix);U(2,ix)],...
                    'ZData',[L(3,ix);U(3,ix)]);
            end
            xyz(pins(ii),mid(:,[1 5 9 13]));
            if ii==1, txt='−Y 翼   /   A 臂'; else, txt='+Y 翼   /   B 臂'; end
            set(tags(ii),'String',txt,'Position',mid(:,13)+R*[.05;side*.12;.28]);
            id=5+8*(ii-1); mount=R.'*(p(:,id)-C);
            anchor=C+R*[.4;.4*(ii-1);mount(3)];
            xyz(roots(ii),[anchor p(:,id)]); xyz(arms(ii),p(:,id:id+7));
            xyz(dots(ii),p(:,id+(1:6))); xyz(tips(ii),p(:,id+7));
        end
        set(stamp,'String',sprintf('t = %.3f s',t));
        for ii=1:3, set(curs(ii),'XData',[t t]); end
        for ii=1:5, set(marks(ii),'XData',t,'YData',Y(idx(k),1+ii)); end
        if ~strcmp(mode,'png'), set(slider,'Value',k); end
    end
    function seek(src,~)
        runNow=false; toggle.String='播放'; paint(round(src.Value)); drawnow
    end
    function playback(~,~)
        if runNow, runNow=false; toggle.String='播放'; return, end
        if frame==N, paint(1); end
        runNow=true; toggle.String='暂停'; start=P(frame,1); clock=tic;
        while runNow && isgraphics(f) && frame<N
            k=find(P(:,1)<=start+.2*toc(clock),1,'last');
            if k~=frame, paint(k); end
            drawnow; pause(.01);
        end
        runNow=false;
        if isgraphics(f)
            if frame==N, set(toggle,'String','重播'); else, set(toggle,'String','播放'); end
        end
    end
    function h=cap(x,y,w,h0,s,fs,col,wt)
        h=annotation(f,'textbox',rect_pos(x,y,w,h0),'String',s,'Color',col,'FontName',font,...
            'FontSize',fs,'FontWeight',wt,'LineStyle','none','VerticalAlignment','middle',...
            'FitBoxToText','off','Margin',0,'Interpreter','none');
    end
    function r=rect_pos(x,y,w,h0)
        r=[x y w h0];
    end
    function rule(y)
        annotation(f,'line',[.04 .96],[y y],'Color',[.82 .86 .89],'LineWidth',.8);
    end
end

function xyz(h,p)
set(h,'XData',p(1,:),'YData',p(2,:),'ZData',p(3,:));
end
