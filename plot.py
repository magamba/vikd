# -*- coding: utf-8 -*-

from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import sys
import os
import logging
import json
import numpy as np

# set matplotlib fontsize
plt.rcParams.update({'font.size' : 24})
plt.rcParams.update({'axes.titlesize' : 28})
plt.rcParams.update({'axes.labelsize' : 24})
plt.rcParams.update({'lines.linewidth' : 4})
plt.rcParams.update({'lines.markersize' : 20})
plt.rcParams.update({'xtick.labelsize' : 24})
plt.rcParams.update({'ytick.labelsize' : 24})

fan_out = [np.sqrt(2.) / 576., np.sqrt(2.) / 512., np.sqrt(2.) / 1152., np.sqrt(2.) / 1024., np.sqrt(2.) / 2304., np.sqrt(2.) / 2304., np.sqrt(2.) / 2304., np.sqrt(2.) / 2048., np.sqrt(2.) /4608., np.sqrt(2.) /4608., np.sqrt(2.) /4608., np.sqrt(2.) /2048., np.sqrt(2.) /4608., np.sqrt(2.) /4608., np.sqrt(2.) /4068., np.sqrt(2.) /4068.]

def compare_bias_first_layer(file_dict, plots_path=None):
  """Plot the bias over epochs for the first layer
     of each network listed in file_dict.
     
     Args:
       file_dict = { "label_1" : {
                                   "epoch_0" : [file_1, file_2, ...], # one file per seed
                                   "epoch_1" : [file_1, file_2, ...],
                                 },
                     "label_2" : {
                                   "epoch_0" : [file_1, file_2, ...], # one file per seed
                                   "epoch_1" : [file_1, file_2, ...],
                                 },
                   }
       plots_path (str) : path + filename where to save the plot, without extension
  """  
  fig, ax = plt.subplots(figsize=(10,10))
  xpos = [int(key) for key in file_dict[next(iter(file_dict))].keys()]
  
  for key in file_dict:
    nseeds = len(file_dict[key]["0"])
    nepochs= len(file_dict[key])
    obs = np.zeros((nseeds, nepochs), dtype=np.float64)
    for epoch_id, epoch in enumerate(file_dict[key]):
      for file_id, filename in enumerate(file_dict[key][epoch]):
        if os.path.isfile(filename):
          with open(filename, 'r') as fp:
            results = json.load(fp, encoding='utf-8')
          obs[file_id, epoch_id] = results["0"]["0"]["mass"] * 100.
        else:
          print("File not found: {}".format(filename))
          sys.exit(1)
      
    mean = np.mean(obs, 0)
    std = np.std(obs, 0)
    
    # plot      
    ax.plot(xpos, mean, label=str(key))
    ax.fill_between(xpos, mean - std, mean + std, alpha=0.2)
  
  ax.set_ylim(38.,100.5)
  ax.set_xlabel('epochs')
  ax.set_ylabel('% negative projections')
  ax.grid()
  box = ax.get_position()
  ax.set_position([box.x0, box.y0, box.width * 0.9, box.height])
  ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='medium')
  plt.tight_layout()
  # save
  if plots_path and os.path.exists(os.path.dirname(plots_path)):
    plt.savefig(plots_path + '.pdf', bbox_inches='tight', dpi=300)
  else:
    plt.show()
    
  plt.close(fig)

def plot_net_bias_per_layer(results, filename, plots_path=None):
  """Plot the bias as a function of layer number, for a single
     network at a given epoch
  """
  bias = []
  for stage_id in results.keys():
    if stage_id in ["arch", "dataset", "seed", "epoch", "net"]:
      continue
    for block_id in results[stage_id]:
      bias_values = results[stage_id][block_id]["mass"]
      bias.append(bias_values)
      
  xpos = np.arange(len(bias))
  labels = ["layer " + str(i) for i in xpos]
  fig, ax = plt.subplots()
  ax.bar(xpos, bias, align='center', alpha=0.8, ecolor='black')
  ax.set_ylabel('% negative projections')
  ax.set_xticks(xpos, rotation='vertical')
  ax.set_xticklabels(labels)
  ax.yaxis.grid(True)
  
  plt.tight_layout()
  
  if plots_path is None:
    plt.show()
  else:
    filename = filename + '.pdf'
    filename = os.path.join(plots_path, filename)
    plt.savefig(filename, bbox_inches="tight", dpi=300)
    
  plt.close(fig)

def plot_3d_histogram(results, filename, plots_path=None):
  """Plot the histogram of projections for all layers
     in results
  """
  
  fig = plt.figure()
  ax = fig.add_subplot(111, projection='3d')
  
  layer_id = 0
  for stage_id in results.keys():
    if stage_id in ["arch", "dataset", "seed", "epoch", "net"]:
      continue
    for block_id in results[stage_id]:
      proj_values = results[stage_id][block_id]["projections"]
      proj_values = np.array(proj_values, dtype=np.float128)
      hist, bins = np.histogram(proj_values, bins='auto')
      xs = (bins[:-1] + bins[1:]) / 2
      ax.bar(bins[:-1], hist, zs=layer_id*10, zdir='y', alpha=0.8)
#     ax.hist(proj_values, zs=layer_id*10, zdir='y', alpha=0.8)
      layer_id += 1

  ax.set_xlabel('Cosine angles')
  ax.set_ylabel('Layer')
  ypos = np.arange(layer_id+1) * 10
  ylabels = [str(i) for i in range(len(ypos))]
  plt.yticks(ypos, ylabels)
  
  if plots_path is None:
    plt.show()
  else:
    filename = filename + '.pdf'
    filename = os.path.join(plots_path, filename)
    plt.savefig(filename, bbox_inches="tight", dpi=300)
    
  plt.close(fig)
  
def bias_strength(results, bias_type):
  """Compute the strength of netwise bias
     for the network represented by results
  """
  mass_values = []
  for stage_id in results.keys():
    if stage_id in ["arch", "dataset", "seed", "epoch", "net"]:
      continue
    for block_id in results[stage_id]:
      mass = results[stage_id][block_id]["mass"]
      mass_values.append(mass)
  nlayers = float(len(mass_values))
  
  strength = 0.
  if bias_type == 'negative':
    for mass in mass_values:
      if mass > 0.5:
        strength += mass
    strength /= nlayers
  elif bias_type == 'positive':
    for mass in mass_values:
      if mass < 0.5:
        strength += mass
    strength = 0.5 + strength / nlayers
  elif bias_type == 'both':
    for mass in mass_values:
      if mass < 0.35 or mass > 0.65:
        strength += mass
    strength /= nlayers
  return strength

def hinton_diagram(results, filename, plots_path=None):
  """Plot Hinton diagram with colour gradient
     of results
     
     results = { "datasets" = ["dataset1", ..., "datasetN"],
                 "models"    = ["model1", ..., "modelN"],
                 "values"   = [[list_for_dataset1], ..., [list_for_datasetN]]
               }
     "values" contains a row-major vectorization of the matrix of dimensions
     (numdatasets, numtask)
  """
  import matplotlib.colorbar as cbar
  
  values = np.array(results["values"])
  xlabels = results["models"]
  ylabels = results["datasets"]
  
  max_value = np.max(np.abs(values))
  
  ax = plt.gca()
  ax.patch.set_facecolor('gray')
  ax.set_aspect('equal', 'box')
  ax.xaxis.set_major_locator(plt.NullLocator())
  ax.yaxis.set_major_locator(plt.NullLocator())
    
  for (x, y), w in np.ndenumerate(values):
    color = plt.cm.coolwarm(np.abs(w) / max_value)
    size = np.sqrt(np.abs(w) / max_value)
    xcenter = x - size / 2
    ycenter = y - size / 2
    rect = plt.Rectangle([xcenter, ycenter], size, size, facecolor=color, edgecolor=color)
    
    ax.add_patch(rect)
  
  ax.autoscale_view()
  ax.set_xticks(np.arange(len(xlabels)))
  ax.set_xticklabels(xlabels)
  ax.set_yticks(np.arange(len(ylabels)))
  ax.set_yticklabels(ylabels)
  ax.invert_yaxis()
  
  cax, _ = cbar.make_axes(ax)
  cb2 = cbar.ColorbarBase(cax, cmap=plt.cm.coolwarm)
  cb2.ax.set_ylabel('bias strength', rotation=-90, va="bottom")
  
  if plots_path is None:
    plt.show()
  else:
    filename = filename + '.pdf'
    filename = os.path.join(plots_path, filename)
    plt.savefig(filename, bbox_inches="tight", dpi=300)
    
  plt.close()

# plot heatmap
def plot_heatmaps(results, filename, plots_path=None):
  """Plot heatmap of loss in accuracy
  """
  try:
    import seaborn as sns
  except ImportError:
    print("Package seaborn required to plot heatmaps. Aborting.")
    sys.exit(1)
  
  # set matplotlib fontsize
  plt.rcParams.update({'font.size' : 20}) # was 24
  plt.rcParams.update({'axes.titlesize' : 22}) # was 26
  plt.rcParams.update({'axes.labelsize' : 20}) # was 24
  plt.rcParams.update({'lines.linewidth' : 4})
  plt.rcParams.update({'lines.markersize' : 20})
  plt.rcParams.update({'xtick.labelsize' : 20}) # was 24
  plt.rcParams.update({'ytick.labelsize' : 20}) # was 24
  
  best_top1_acc = results["top1_test"]
  nepochs = len(results["init_from_epoch"])
  nlayers = len(results["init_from_epoch"][next(iter(results["init_from_epoch"]))])
  
  xlabels = range(1, nlayers+1)
  ylabels = list(results["init_from_epoch"].keys())
  
  acc_loss = np.zeros((nepochs, nlayers), dtype=np.float)
  best_acc = np.ones(nlayers, dtype=np.float) * float(best_top1_acc)
  
  for epoch_id, epoch in enumerate(results["init_from_epoch"]):
    accuracies = np.array(results["init_from_epoch"][epoch])
    acc_loss[epoch_id] = (best_acc - accuracies) / best_top1_acc
  
  ax = sns.heatmap(acc_loss, xticklabels=xlabels, yticklabels=ylabels, linewidth=0.5)
  
  if plots_path is not None:
    filename = os.path.join(plots_path, filename + '.pdf')
    plt.savefig(filename, bbox_inches="tight", dpi=300)
  else:
    plt.show()

def plot_histograms_init(results_init, results_epoch, filename=None, save_path=None):
  """Plot the histogram of observations for each stage and block
     of the network.
     (Optional) save plots to file if a filename and path are specified.
  """
  xmin = 0.
  xmax = 0.
  for stage_id in results_epoch:
    if stage_id in ["arch", "dataset", "seed", "epoch", "net"]:
      continue
    for block_id, block_id_init in zip(results_epoch[stage_id], results_init[stage_id]):
      xmin_temp = np.min(results_epoch[stage_id][block_id]["projections"])
      xmax_temp = np.max(results_epoch[stage_id][block_id]["projections"])
      if xmin_temp < xmin:
        xmin = xmin_temp
      if xmax < xmax_temp:
        xmax = xmax_temp
      
      xmin_temp = np.min(results_init[stage_id][block_id]["projections"])
      xmax_temp = np.max(results_init[stage_id][block_id]["projections"])
      if xmin_temp < xmin:
        xmin = xmin_temp
      if xmax < xmax_temp:
        xmax = xmax_temp
      
  layer_id = 0
  for stage_id in results_epoch:
    if stage_id in ["arch", "dataset", "seed", "epoch", "net"]:
      continue
    for block_id, block_id_init in zip(results_epoch[stage_id], results_init[stage_id]):
      fig_filename = filename + '_S' + str(stage_id) + 'L' + str(layer_id) + '.pdf'
      try:
        epoch = str(results_epoch["epoch"])
        epoch = "epoch " + epoch
      except KeyError:
        epoch = "pretrained"
      
      plot_histogram_compare(results_init[stage_id][block_id]["projections"],
                             results_epoch[stage_id][block_id]["projections"],
                             fig_filename, save_path, epoch,
                             xmin, xmax, title='Layer ' + str(layer_id+1))
      layer_id += 1
      
def _gaussian(x, mean, std):
  return 1. / (np.sqrt(2. * np.pi) * std) * np.exp(-0.5 * ((x - mean)/std)**2)

def plot_histogram_compare_gaussian(data_init, data_epoch, filename, save_path=None, epoch='pretrained', xmin=None, xmax=None, title=None):
  """Plot histogram showing the distribution of data_init and data
     If a filename and path are specified, the plot is saved to file.
     If provided set xlim to be [xmin, xmax]
  """
  fig, ax = plt.subplots()
  layer_id = int(title) -1
  std = fan_out[layer_id]
  x = np.linspace(np.min(data_epoch), np.max(data_epoch))
  #ax.hist(data_init, bins='auto', alpha=0.5, label='init')
  ax.plot(x, _gaussian(x, 0, std), label=epoch)
  ax.hist(data_epoch, bins='auto', alpha=0.5, label=epoch, density=True)
  #ax.legend(loc='best', fontsize='small')
  ax.axvline(x=0., color='r')
  
  model_name = str(filename).split(".")[0]
  if title is None:
    ax.set_title('Distribution of cosine angles')
  else:
    ax.set_title(title)
  ax.yaxis.grid(True)
  ax.set_xlim((xmin, xmax)) # passing None leaves the limit unchanged

  plt.tight_layout()
  
  if save_path is not None:
    plt.savefig(os.path.join(save_path, filename), bbox_inches="tight", dpi=300)
  else:
    plt.show()
    
  plt.close(fig)

def plot_histogram_compare(data_init, data_epoch, filename, save_path=None, epoch='pretrained', xmin=None, xmax=None, title=None):
  """Plot histogram showing the distribution of data_init and data
     If a filename and path are specified, the plot is saved to file.
     If provided set xlim to be [xmin, xmax]
  """
  fig, ax = plt.subplots()
  xmin = np.min(data_init + data_epoch)
  xmax = np.max(data_init + data_epoch)
  
  ax.hist(data_init, bins='auto', alpha=0.5, label='init')
  ax.hist(data_epoch, bins='auto', alpha=0.5, label=epoch)
  #ax.legend(loc='best', fontsize='small')
  ax.axvline(x=0., color='r')
  
  model_name = str(filename).split(".")[0]
  if title is None:
    ax.set_title('Distribution of cosine angles')
  else:
    ax.set_title(title)
  ax.yaxis.grid(True)
  ax.set_xlim((xmin, xmax)) # passing None leaves the limit unchanged

  plt.tight_layout()
  
  if save_path is not None:
    plt.savefig(os.path.join(save_path, filename), bbox_inches="tight", dpi=300)
  else:
    plt.show()
    
  plt.close(fig)

# plot histogram
def plot_histogram(data, filename, save_path=None):
  """Plot histogram showing the distribution of data
     If a filename and path are specified, the plot is saved to file.
  """
  fig, ax = plt.subplots()
  ax.hist(data, bins='auto')
  ax.axvline(x=0., color='r')
  
  model_name = str(filename).split(".")[0]
  ax.set_title('Distribution of cosine angles: ' + model_name)
  ax.yaxis.grid(True)

  plt.tight_layout()
  
  if save_path is not None:
    plt.savefig(os.path.join(save_path, filename), bbox_inches="tight", dpi=300)
  else:
    plt.show()
    
  plt.close(fig)
  
def plot_histograms(results_dict, filename=None, save_path=None):
  """Plot the histogram of observations for each stage and block
     of the network.
     (Optional) save plots to file if a filename and path are specified.
  """
  layer_id = 0
  for stage_id in results_dict:
    if stage_id in ["arch", "dataset", "seed", "epoch"]:
      continue
    if stage_id == "net":
      fig_filename = filename + '_net.pdf'
      plot_histogram(results_dict[stage_id]["projections"], fig_filename, save_path)
      continue
    for block_id in results_dict[stage_id]:
      fig_filename = filename + '_S' + str(stage_id) + 'L' + str(layer_id) + '.pdf'
      plot_histogram(results_dict[stage_id][block_id]["projections"], fig_filename, save_path)
      layer_id += 1

def plot_stats_over_epochs(avg_stats, train_acc=None, val_acc=None, train_loss=None, val_loss=None, lr_ticks=None, regularization_loss=None, save_path=None):
  """Plot each measure in avg_stats over epochs, for each layer and for the entire network.
     If provided, also plot the train and validation accuracy.
     
     Args:
       avg_stats: dictionary of the form
         avg_stats = {
          "epoch_id" : np.array(2, nlayers, nstats)
         }
         where array[0, :, :] is the mean measure
         and   array[1, :, :] is its std
  """  
  from matplotlib.ticker import FixedLocator, MultipleLocator
  
  xpos = []
  nlayers = len(avg_stats[next(iter(avg_stats))][0, :, 0])
  nstats = len(avg_stats[next(iter(avg_stats))][0, 0, :])
  mean_mean = np.zeros((nlayers, len(avg_stats)))
  mass_mean = np.zeros((nlayers, len(avg_stats)))
  mean_std = np.zeros((nlayers, len(avg_stats)))
  mass_std = np.zeros((nlayers, len(avg_stats)))
  
  l2_dist_mean = np.zeros((nlayers, len(avg_stats)))
  l2_dist_std = np.zeros((nlayers, len(avg_stats)))
  l_inf_dist_mean = np.zeros((nlayers, len(avg_stats)))
  l_inf_dist_std = np.zeros((nlayers, len(avg_stats)))
    
  epoch_id = 0
  for epoch in avg_stats:
    xpos.append(int(epoch))
    mean_mean[:, epoch_id] = avg_stats[str(epoch)][0, :, 0]
    mass_mean[:, epoch_id] = avg_stats[str(epoch)][0, :, 1]
    l2_dist_mean[:, epoch_id] = avg_stats[str(epoch)][0, :, 2]
    l_inf_dist_mean[:, epoch_id] = avg_stats[str(epoch)][0, :, 3]
    mean_std[:, epoch_id] = avg_stats[str(epoch)][1, :, 0]
    mass_std[:, epoch_id] = avg_stats[str(epoch)][1, :, 1]
    l2_dist_std[:, epoch_id] = avg_stats[str(epoch)][1, :, 2]
    l_inf_dist_std[:, epoch_id] = avg_stats[str(epoch)][1, :, 3]
    epoch_id += 1
  
  # normalize distance from init
  max_l2_dist = np.max(l2_dist_mean.reshape(-1))
  max_l_inf_dist = np.max(l_inf_dist_mean.reshape(-1))
  l2_dist_mean = l2_dist_mean / max_l2_dist * 100.
  l_inf_dist_mean = l_inf_dist_mean / max_l_inf_dist * 100.
  l2_dist_std = l2_dist_std / max_l2_dist * 100.
  l_inf_dist_std = l_inf_dist_std / max_l_inf_dist * 100.
  
  stats = [[mean_mean, mean_std], 
           [mass_mean, mass_std], 
           [l2_dist_mean, l2_dist_std], 
           [l_inf_dist_mean, l_inf_dist_std]]
           
  titles = ['mean of projections (logscale)', 
            '% negative projections', 
            'L2 distance from init',
            'L_inf distance from init'
           ]
  
  nfigs = len(stats) +2 # +2 plots for netwise stats
  split_at = nlayers if nlayers < 8 else int(np.floor(nlayers / 2.))

  for fig_id in range(nfigs):
    nsplits = 2 if nlayers < 8 or fig_id < 2 else 3 # +1 for learning dynamics
    fig, axs = plt.subplots(nsplits, figsize=(15,15), sharex=True, num=fig_id, clear=True)
    
    for layer_id in range(nlayers):
      label = 'net' if layer_id == 0 else 'layer ' + str(layer_id)
      if fig_id < 2: 
        axs[0].plot(xpos, stats[fig_id][0][layer_id], label=label)
        axs[0].fill_between(xpos, stats[fig_id][0][layer_id] - stats[fig_id][1][layer_id], stats[fig_id][0][layer_id] + stats[fig_id][1][layer_id], alpha=0.2)
        axs[0].set_ylabel(titles[fig_id])
        break
      else:
        if layer_id == 0:
          continue
        stat_id = fig_id -2
        split_id = 0 if layer_id < split_at else 1
        axs[split_id].plot(xpos, stats[stat_id][0][layer_id], label=label)
        axs[split_id].fill_between(xpos, stats[stat_id][0][layer_id] -stats[stat_id][1][layer_id], stats[stat_id][0][layer_id] + stats[stat_id][1][layer_id], alpha=0.2)
        axs[split_id].set_ylabel(titles[stat_id])
       
    plots_labels = []     
    if train_acc is not None:
      p_, = axs[nsplits-1].plot(xpos, train_acc[0,:], '-', color='tab:blue', label='train acc')
      axs[nsplits-1].fill_between(xpos, train_acc[0, :] - train_acc[1, :], train_acc[0,:] + train_acc[1, :], alpha=0.2)
      plots_labels.append(p_)
      
    if val_acc is not None:
      p_, = axs[nsplits-1].plot(xpos, val_acc[0,:], '--', color='tab:orange', label='val acc')
      axs[nsplits-1].fill_between(xpos, val_acc[0, :] - val_acc[1, :], val_acc[0,:] + val_acc[1, :], alpha=0.2)
      plots_labels.append(p_)
    
    losses = [l is not None for l in [train_loss, val_loss, regularization_loss]]
    axs_loss, second_axis = (axs[nsplits-1].twinx(), True) if True in losses else (axs[nsplits-1], False)
      
    if train_loss is not None:
      p_, = axs_loss.plot(xpos, train_loss[0,:], '-', color='tab:green', label='train loss')
      axs_loss.fill_between(xpos, train_loss[0, :] - train_loss[1, :], train_loss[0,:] + train_loss[1, :], alpha=0.2)
      plots_labels.append(p_)
    
    if val_loss is not None:
      p_, = axs_loss.plot(xpos, val_loss[0,:], '--', color='tab:red', label='val loss')
      axs_loss.fill_between(xpos, val_loss[0, :] - val_loss[1, :], val_loss[0,:] + val_loss[1, :], alpha=0.2)
      plots_labels.append(p_)
      
    if regularization_loss is not None:
      p_, = axs_loss.plot(xpos, regularization_loss[0,:], ':', color='tab:purple', label='regularization loss')
      axs_loss.fill_between(xpos, regularization_loss[0, :] - regularization_loss[1, :], regularization_loss[0,:] + regularization_loss[1, :], alpha=0.2)
      plots_labels.append(p_)
    
    if second_axis:
      axs[nsplits-1].set_ylabel('Accuracy')
      axs_loss.set_ylabel('Loss')
    
    for ax_id, ax in enumerate(axs.ravel()):
      if lr_ticks is not None:
        ax.plot(lr_ticks, np.full_like(lr_ticks, -0.1), '|r', markeredgewidth=2)
      if ax_id == len(axs.ravel()) -1:
        ax.set_xlabel('epochs')
        
      ax.set_xlim(0,300)
        
      ax.tick_params(which='major', width=2.00)
      ax.tick_params(which='major', length=10)
      ax.tick_params(which='minor', width=1.5)
      ax.tick_params(which='minor', length=7.5)
      ax.tick_params(which='major', axis='x', labelrotation=90)
      ax.xaxis.set_major_locator(MultipleLocator(10))
      minors = np.linspace(0, 10, 11)[1:-1]
      ax.xaxis.set_minor_locator(FixedLocator(minors))
      ax.grid(which='major', color='#CCCCCC')
      ax.grid(which='minor', color='#CCCCCC', linestyle=':')
      

      box = ax.get_position()
      ax.set_position([box.x0, box.y0, box.width * 0.8, box.height]) 
      if ax_id == len(axs.ravel()) -1:
        ax.legend(plots_labels, [p_.get_label() for p_ in plots_labels], loc='center left', bbox_to_anchor=(1.1, 0.5), fontsize='medium')
      else:
        ax.legend(loc='center left', bbox_to_anchor=(1.1, 0.5), fontsize='medium')
      
      if fig_id == 1 or fig_id > 2:
        ax.set_ylim(0.,102.)
      elif ax_id == nsplits-1:
        ax.set_ylim(0.,102.)
    
#    ax_grid = fig.add_subplot(111, zorder=-1)
#    for _, spine in ax_grid.spines.items():
#      spine.set_visible(False)
#    ax_grid.tick_params(labelleft=False, labelbottom=False, left=False, right=False)
#    ax_grid.get_shared_x_axes().join(ax_grid, axs[0])
#    ax_grid.grid(axis="x")
    
    plt.tight_layout()

    if save_path is not None:
      if fig_id < 2:
        filename = 'negative_projections_net_' + str(fig_id) + '.pdf'
      else:
        filename = 'negative_projections_layers_' + str(fig_id) + '.pdf'
      plt.savefig(os.path.join(save_path, filename), bbox_inches='tight', dpi=300)
    else:
      plt.show()
    
    plt.close(fig_id)

def load_json(file_handler):
  """Generator returning a dictionary of results
     for each line in file_handles
  """
  logger = logging.getLogger('plots')
  
  for line in file_handler:
    line = line.strip()
    logger.info('Loading {}'.format(line))
    with open(line, 'rb') as l:
      results_dict = json.load(l, encoding='utf-8')
    yield results_dict

def num_layers(results):
  """Compute number of layers in results
  """
  num_layers = 0
  for key in results:
    if key in ["net", "arch", "dataset", "seed", "epoch"]:
      continue
    num_layers += len(results[key])
  return num_layers
    
def collect_stats(results, nseeds, nlayers, stats=None):
  """Parse the result dictionary and collect statistics therein.
      
      If stats is not None, results are inserted into stats
      otherwise, a new dictionary is created and returned.
      
      Args:
        nseeds: total number of independent seeds
        nlayers: number of conv layers in the network
        results: dictionary of the form
        
        results = {
          "0" = { ... }, # stage 1
          "1" = {   # stage 2
            "0" = { # block 1
                    "projections" : [], # projection values
                    "mass" : mass, # prob mass of negative_projections
                    "mean" : mean, # mean observed projection
                    "l2_dist" : l2_dist, # L2 distance from initialization
                    "l_inf_dist" : l_inf_dist, # L-infinity distance from initialization
                  }
            "1" = { ... } # block 2
            },
          "net" = {
                    "projections": [], # netwise projections
                    "mass" : perc, # netwise % of negative projections
                    "mean" : mass, # netwise mean observed projection
                  }
        }
      
      Return:
      stats: dictionary of the form
        stats = {
          "epoch_id" = np.array((num_seeds, num_layers+1, num_stats))
        }
        where array[:,0,:] are netwise statistics
  """
  try:
    seed = int(results["seed"])
  except KeyError:
    seed = 0
  nseed = int(nseeds)
  seed = seed % nseeds
  epoch = results["epoch"]
  
  if stats is None:
    stats = {}
    
  try:
    epoch_stats = stats[str(epoch)]
  except KeyError:
    epoch_stats = np.zeros((nseeds, nlayers+1, 4), dtype=np.float)
  
  layer_id = 1
  for key in results:
    if key in ["arch", "dataset", "seed", "epoch"]:
      continue
    if key == "net":
      mean_proj = results[key]["mean"]
      mean_proj = np.log10(mean_proj + 1.) if mean_proj <= 0 else - np.log10(- mean_proj +1.)
      epoch_stats[seed, 0, :2] = (mean_proj, results[key]["mass"] * 100.)
      continue
    for layer in results[key]:
      mean_proj = results[key][layer]["mean"]
      mean_proj = np.log10(mean_proj + 1.) if mean_proj <= 0 else - np.log10(- mean_proj +1.)
      epoch_stats[seed, layer_id, :] = (mean_proj, results[key][layer]["mass"] * 100., results[key][layer]["l2_dist"], results[key][layer]["l_inf_dist"])
      layer_id += 1
  
  stats[str(epoch)] = epoch_stats
  return stats
  
def mean_and_std(stats):
  """Compute mean and std for a dictionary stats of the form:
       stats = {  
          "epoch_id" = np.array((num_seeds, num_layers+1, num_stats))
        }
        where array[:,0,:] are netwise statistics
  """
  avg_stats = {}
  for epoch in stats:
    epoch_stats = stats[epoch]
    mean = np.mean(epoch_stats, 0)
    std = np.std(epoch_stats, 0)
    avg_stats[epoch] = np.stack((mean, std))
  return avg_stats
  
def main(args):
  """Main
  """
  if not os.path.exists(args.load_from):
    raise FileNotFoundError('File {} does not exist.'.format(args.load_from))

  plots_path = prepare_dirs(args)
  logger = logging.getLogger('plots')
  
  logger.info("Collecting statistics...")
  with open(args.load_from, 'r') as fp:
    stats = None
    for results in load_json(fp): # iterate through stored results
      if stats is None:
        arch = results["arch"]
        dataset = results["dataset"]
        nlayers = int(num_layers(results))
      stats = collect_stats(results, args.seeds, nlayers, stats)
  
  # average statistics
  avg_stats = mean_and_std(stats)

  train_acc, val_acc = None, None
  train_loss, val_loss = None, None
  lr_ticks = None
  reg_loss = None
  # if train_acc, load it
  if os.path.exists(args.train_acc):
    train_acc = np.load(args.train_acc)
  
  # if val_acc, load it
  if os.path.exists(args.val_acc):
    val_acc = np.load(args.val_acc)
    
  if os.path.exists(args.train_loss):
    train_loss = np.load(args.train_loss)
    #max_loss = np.max(train_loss[0])
    #train_loss = train_loss / max_loss * 100.
    
  if os.path.exists(args.val_loss):
    val_loss = np.load(args.val_loss)
    #max_loss = np.max(val_loss[0])
    #val_loss = val_loss / max_loss * 100.
    
  if os.path.exists(args.lr_ticks):
    lr_ticks = np.load(args.lr_ticks)
    
  if os.path.exists(args.reg_loss):
    reg_loss = np.load(args.reg_loss)
    #max_reg_loss = np.max(reg_loss[0])
    #reg_loss = reg_loss / max_reg_loss * 100.
  
  # plot layers and networks statistics
  if args.save:
    save_path = os.path.join(plots_path, dataset)
    save_path = os.path.join(save_path, arch)
    if not os.path.exists(save_path):
      os.makedirs(save_path)
  else:
    save_path = None
  plot_stats_over_epochs(avg_stats, train_acc, val_acc, train_loss, val_loss, lr_ticks, reg_loss, save_path)

def get_arg_parser():
  """Parse command line arguments
  """
  import argparse
  parser = argparse.ArgumentParser("Plot statistics over epochs given snapshots of the same model.")
  
  # path where to store/load models
  parser.add_argument("--plots", type=str, default='./plots', help="The dirname where to store plots [default = './plots'].")
  
  # whether to save the plots to file
  parser.add_argument("--save", default=False, action='store_true', help="Save plots to file.")
  
  # number of relative runs
  parser.add_argument("--seeds", type=int, default=0, help="Total number of independent seeds. If the listed seeds are not in the range [0, nseeds), this value is used to normalize the range.")
  
  # logfile
  parser.add_argument("--log", type=str, default='plots.log', help="Logfile name [default = 'plots.log'].")
  # paths to saved json results
  parser.add_argument("--load-from", type=str, default='', help="File with the list of saved results, one for each line.")
  
  # path to numpy array of val accuracy
  parser.add_argument("--train-acc", type=str, default='', help="(Optional) path to numpy array of train accuracy over epochs.")
  # path to numpy array of train accuracy
  parser.add_argument("--val-acc", type=str, default='', help="(Optional) path to numpy array of validation accuracy over epochs.")
  # path to numpy array of val accuracy
  parser.add_argument("--train-loss", type=str, default='', help="(Optional) path to numpy array of train loss over epochs.")
  # path to numpy array of train accuracy
  parser.add_argument("--val-loss", type=str, default='', help="(Optional) path to numpy array of validation loss over epochs.")
  # path to numpy array of regularization loss
  parser.add_argument("--reg-loss", type=str, default='', help="(Optional) path to numpy array of regularization loss over epochs.")
  # path to numpy array of lr schedule
  parser.add_argument("--lr-ticks", type=str, default='', help="(Optional) path to numpy array lr schedule. List of epochs where lr is changed during training.")
  
  args = parser.parse_args()
  return args

def prepare_dirs(args):
  """Prepare directories to store results
  """
  logs_path = os.path.join('./log', 'plots')
  plots_path = args.plots
    
  if not os.path.exists(plots_path):
    os.makedirs(plots_path)
  
  if not os.path.exists(logs_path):
    os.makedirs(logs_path)
    
  logfile = os.path.join(logs_path, args.log)
  logger = init_logger('plots', logfile)
  
  return plots_path

def init_logger(logger_name, logfile):
  """Init logger and sets logging options
  
    Args:
      logger_name  name of the logger instance
  """
  # init logging
  logger = logging.getLogger(logger_name)
  logger.setLevel(logging.DEBUG)
  f_handler = logging.FileHandler(logfile)
  f_handler.setLevel(logging.DEBUG)
  c_handler = logging.StreamHandler()
  c_handler.setLevel(logging.ERROR)
  
  formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
  f_handler.setFormatter(formatter)
  c_handler.setFormatter(formatter)
  logger.addHandler(f_handler)
  logger.addHandler(c_handler)
  return logger

if __name__ == '__main__':
  import signal
  signal.signal(signal.SIGINT, lambda x, y: sys.exit(0))
  
  args = get_arg_parser()
  main(args)
