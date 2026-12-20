function fractional_heat_spectral
L = 20;
N = 256;
R = 1;
dx = L/N;
x = -L/2 + (0:N-1)*dx;
[X,Y] = meshgrid(x,x);
r = hypot(X,Y);
u0 = zeros(N,N);
mask = r < R;
u0(mask) = exp(1-1./(1-(r(mask)/R).^2));
k = 2*pi*[0:N/2-1,-N/2:-1]/L;
[KX,KY] = meshgrid(k,k);
K2 = KX.^2+KY.^2;
U0 = fft2(u0);
svals = [0.2,0.4,0.6,0.8,1.0];
times = linspace(0,0.6,25);
plot_times = [0.10,0.30,0.60];
logfloor = 1e-12;
U = zeros(N,N,numel(times),numel(svals));
for j = 1:numel(svals)
    multiplier = K2.^svals(j);
    for n = 1:numel(times)
        U(:,:,n,j) = real(ifft2(exp(-times(n)*multiplier).*U0));
    end
end
verify_solution(U,u0,dx);
outdir = fullfile(fileparts(mfilename('fullpath')),'results_matlab');
if ~exist(outdir,'dir'), mkdir(outdir); end
magma_map = magma_palette();
colors = viridis_palette();

f = make_figure(16,3.2);
tl = tiledlayout(f,1,numel(svals),'Padding','compact','TileSpacing','compact');
ims = gobjects(numel(svals),1);
for j = 1:numel(svals)
    ax = nexttile(tl);
    ims(j) = imagesc(ax,x,x,log10(max(u0,logfloor)),[-9,0]);
    axis(ax,'image');
    set(ax,'YDir','normal','XTick',[],'YTick',[],'FontSize',11,'Box','on');
    title(ax,sprintf('s=%.1f',svals(j)),'FontWeight','normal');
    colormap(ax,magma_map);
end
cb = colorbar(ax);
cb.Layout.Tile = 'east';
cb.Ticks = [-8,-6,-4,-2,0];
for n = 1:numel(times)
    t = times(n);
    for j = 1:numel(svals)
        set(ims(j),'CData',log10(max(U(:,:,n,j),logfloor)));
    end
    title(tl,sprintf('t=%.2f',t),'FontWeight','normal');
    png = '';
    if any(abs(t-plot_times)<1e-12)
        png = fullfile(outdir,sprintf('heatmaps_t%.2f.png',t));
    end
    write_frame(f,fullfile(outdir,'fractional_heat_log_heatmaps.gif'),n,png);
end
close(f);

f = make_figure(7.6,4.7);
ax = axes('Parent',f,'Position',[0.13,0.13,0.84,0.76]);
[~,mid] = min(abs(x));
lines = gobjects(numel(svals),1);
hold(ax,'on');
for j = 1:numel(svals)
    lines(j) = semilogy(ax,x,max(U(mid,:,1,j),logfloor),...
        'LineWidth',2.2,'Color',colors(j,:));
end
set(ax,'YScale','log','FontSize',11,'Box','on');
xlim(ax,[-8,8]);
ylim(ax,[1e-9,1.2]);
xlabel(ax,'x');
ylabel(ax,'u(t,x,0)');
legend(ax,lines,compose('s=%.1f',svals),'Location','south','NumColumns',3,'Box','off');
for n = 1:numel(times)
    t = times(n);
    for j = 1:numel(svals)
        set(lines(j),'YData',max(U(mid,:,n,j),logfloor));
    end
    title(ax,sprintf('t=%.2f',t),'FontWeight','normal');
    png = '';
    if any(abs(t-plot_times)<1e-12)
        png = fullfile(outdir,sprintf('cross_sections_t%.2f.png',t));
    end
    write_frame(f,fullfile(outdir,'fractional_heat_cross_sections.gif'),n,png);
end
close(f);

f = make_figure(7,4.6);
ax = axes('Parent',f);
hold(ax,'on');
for j = 1:numel(svals)
    tail = zeros(size(times));
    for n = 1:numel(times)
        u = U(:,:,n,j);
        tail(n) = dx^2*sum(u(r>2));
    end
    plot(ax,times,tail,'LineWidth',2,'Color',colors(j,:));
end
xlabel(ax,'t');
ylabel(ax,'Mass outside r=2');
legend(ax,compose('s=%.1f',svals),'Location','best','Box','off');
set(ax,'FontSize',11,'Box','on');
print(f,fullfile(outdir,'tail_mass.png'),'-dpng','-r150');
close(f);

f = make_figure(5,4.4);
ax = axes('Parent',f);
imagesc(ax,x,x,u0,[0,1]);
axis(ax,'image');
set(ax,'YDir','normal','XTick',[],'YTick',[],'FontSize',11);
colormap(ax,magma_map);
colorbar(ax);
title(ax,'Initial data','FontWeight','normal');
print(f,fullfile(outdir,'initial_data.png'),'-dpng','-r150');
close(f);
assert(numel(imfinfo(fullfile(outdir,'fractional_heat_log_heatmaps.gif'))) == numel(times));
assert(numel(imfinfo(fullfile(outdir,'fractional_heat_cross_sections.gif'))) == numel(times));
fprintf('Generated GIFs and PNG figures in %s\n',outdir);
end

function verify_solution(U,u0,dx)
assert(all(~isnan(U(:)) & ~isinf(U(:))));
error_initial = 0;
for j = 1:size(U,4)
    error_initial = max(error_initial,max(abs(U(:,:,1,j)-u0),[],'all'));
end
mass0 = dx^2*sum(u0(:));
mass = dx^2*squeeze(sum(sum(U,1),2));
error_mass = max(abs(mass(:)-mass0));
energy = dx^2*squeeze(sum(sum(U.^2,1),2));
energy_increase = max(diff(energy,1,1),[],'all');
separation = inf;
for j = 1:size(U,4)-1
    separation = min(separation,max(abs(U(:,:,end,j)-U(:,:,end,j+1)),[],'all'));
end
assert(error_initial < 1e-12);
assert(error_mass < 1e-10);
assert(energy_increase <= 1e-10);
assert(separation > 1e-3);
assert(min(U(:)) > -1e-10);
fprintf('Initial condition max error: %.3e\n',error_initial);
fprintf('Maximum mass conservation error: %.3e\n',error_mass);
fprintf('Maximum L2-energy change per frame: %.3e\n',energy_increase);
fprintf('Minimum final adjacent-order separation (L-infinity): %.3e\n',separation);
fprintf('Minimum solution value: %.3e\n',min(U(:)));
fprintf('Numerical checks passed.\n');
end

function f = make_figure(w,h)
f = figure('Visible','off','Color','w','Units','inches',...
    'Position',[1,1,w,h],'PaperUnits','inches',...
    'PaperPositionMode','manual','PaperPosition',[0,0,w,h],...
    'PaperSize',[w,h],'InvertHardcopy','off');
end

function write_frame(f,gifname,n,pngname)
drawnow;
tmp = [tempname,'.png'];
print(f,tmp,'-dpng','-r150');
if ~isempty(pngname), copyfile(tmp,pngname,'f'); end
rgb = imread(tmp);
delete(tmp);
[im,map] = rgb2ind(rgb,256,'nodither');
if n == 1
    imwrite(im,map,gifname,'gif','LoopCount',Inf,'DelayTime',0.25);
else
    imwrite(im,map,gifname,'gif','WriteMode','append','DelayTime',0.25);
end
end

function cmap = magma_palette
anchors = [
    0.001462 0.000466 0.013866;
    0.013708 0.011771 0.068667;
    0.039608 0.031090 0.133515;
    0.074257 0.052017 0.202660;
    0.118405 0.066479 0.286321;
    0.165308 0.067911 0.361816;
    0.218512 0.061158 0.425392;
    0.271994 0.060994 0.465660;
    0.329114 0.075972 0.489287;
    0.378211 0.095332 0.500067;
    0.426877 0.115395 0.505714;
    0.475780 0.134577 0.507921;
    0.531507 0.154739 0.506895;
    0.581819 0.171596 0.502777;
    0.632805 0.187893 0.495332;
    0.684224 0.204286 0.484219;
    0.742004 0.224025 0.467018;
    0.792427 0.244242 0.447543;
    0.840636 0.268953 0.424666;
    0.884651 0.300530 0.400047;
    0.925937 0.346844 0.374959;
    0.953099 0.397563 0.361438;
    0.971582 0.454210 0.361030;
    0.983485 0.513280 0.374198;
    0.991558 0.580107 0.402441;
    0.995480 0.639027 0.436607;
    0.997186 0.697349 0.477182;
    0.997138 0.755190 0.522806;
    0.995424 0.819875 0.579140;
    0.992831 0.877168 0.633109;
    0.989815 0.934329 0.690198;
    0.987053 0.991438 0.749504;
];
cmap = interp1(linspace(0,1,size(anchors,1)),anchors,linspace(0,1,256),'linear');
end

function colors = viridis_palette
colors = [
    0.282623 0.140926 0.457517;
    0.199430 0.387607 0.554642;
    0.121831 0.589055 0.545623;
    0.335885 0.777018 0.402049;
    0.876168 0.891125 0.095250;
];
end
