import sys
import optparse
import os
from DataImportClass import DataImporter
from ClusteringClass import Clustering
from VisualizationClass import Visualization
from PrintLogoClass import PrintLogo
from GroupingClass import Grouping
from ExportingClass import Exporting
from LogClass import LoggerSetup  # Correct import from ClassLog
from StreamClass import StreamTrajectory
import traceback


def parse_arguments():
    """
    Parse command line arguments.

    :return: Parsed arguments.
    """
    parser = optparse.OptionParser(
        usage='python ./Cytophenograph/cytophenograph.v7.py [options]',
        version='7.0'
    )
    parser.add_option('-a', action="store_true", dest="arcsin", default=False,
                      help='Perform arcsinh scaling on data.')
    parser.add_option('--arcsin_cofactor', action="store", dest="arcsin_cofactor", type=int, default=5,
                      help="Specify the cofactor for arcsinh scaling. Range: 1-150.")
    parser.add_option('-b', action="store_true", dest="batch_bool", default=False,
                      help='Perform batch correction with cyCombine.')
    parser.add_option('-c', type='choice', choices=['Phenograph', 'VIA', 'FlowSOM'], dest="clustering",
                      default="Phenograph", help='Tool selecting for clustering. Options: [Phenograph, VIA, FlowSOM].')
    parser.add_option('-e', type='choice', choices=['Sample', 'Cell_type', 'ID', 'EXP', 'Time_point', 'Condition'],
                      dest="batchcov", default="Sample", help='Covariate to correct with cyCombine.')
    parser.add_option('-f', type='choice', choices=['All', 'Balanced', 'Fixed'], dest="downsampling",
                      default="All", help='Concatenation Method: [All, Balanced, Fixed].')
    parser.add_option('-g', action="store", dest="cellnumber", default=1000, type=int,
                      help='Number of events for downsampling.')
    parser.add_option('-i', action="store", dest="input_folder", help='Absolute path of folder with CSV files.')
    parser.add_option('-k', action="store", dest="kmeancoef", default='30', type='string',
                      help='Number of nearest neighbors for Phenograph. Default: 30')
    parser.add_option('-l', action="store", dest="fileformat", choices=['CSV', 'FCS'], default='CSV',
                      type='choice', help='Format of input files. Default: CSV')
    parser.add_option('-m', action="store", dest="markerlist",
                      help='Text file with features to exclude during clustering.')
    parser.add_option('-n', action="store", dest="analysis_name", help='Analysis name.')
    parser.add_option('-o', action="store", dest="output_folder",
                      help='Absolute path of output folder. Use an empty folder.')
    parser.add_option('-p', action="store", dest="pheno", default="Condition",
                      help='Excel file with metadata: Sample-Cell_type-EXP-ID-Time_point-Condition-Count.')
    parser.add_option('-r', type='choice', choices=['Full', 'UMAP', 'Clustering'], dest="runtime",
                      default="Full", help='Runtime option: [Full, UMAP, Clustering].')
    parser.add_option('-t', action="store", dest="thread", type=int, default=1, help='Number of jobs.')
    parser.add_option('-w', action="store", dest="knn", default=30, type=int,
                      help='Number of K-Nearest Neighbors for VIA. Range: 5-100. Default: 30')
    parser.add_option('-y', action="store", dest="maxclus", default=31, type=int,
                      help='Exact number of clusters for meta-clustering. Max: 31.')
    parser.add_option('-z', action="store", dest="resolution", default=1.0, type=float,
                      help='Resolution for VIA clustering. Range: 0.2-1.5. Default: 1.0')
    parser.add_option('--dimensionality_reduction', type='choice', choices=['UMAP', 'PACMAP'],
                      dest="dimensionality_reduction", default="UMAP",
                      help='Dimensionality reduction method: [UMAP, PaCMAP]. Default: UMAP')
    parser.add_option('-T', action="store_true", dest="trajectory_analysis", default=False,
                      help="Perform trajectory analysis using StreamTrajectory. Default: False.")
    parser.add_option('--remove_outliers', action="store_true", dest="remove_outliers", default=False,
                      help="Remove outliers from data. Default: False.")
    parser.add_option('--group_features', action="store", dest="group_features", type="str",
                      help="Specify a list of features separated by commas (e.g., 'Cell_type,EXP,ID').")
    parser.add_option('--enable_group_features_combination', action="store_true",
                      dest="enable_group_features_combination", default=False,
                      help="Activate or deactivate group features combination. Default: False.")
    parser.add_option('--explainability', action="store_true", dest="explainability", default=False,
                      help="Enable explainability analysis (e.g., SHAP). Default: False.")
    parser.add_option('--MN_ratio', action="store", dest="MN_ratio", type=float, default=0.5,
                      help="Set the minimum-maximum ratio (MN_ratio). Default: 0.5. Range: 0.1-2.0.")
    parser.add_option('--FP_ratio', action="store", dest="FP_ratio", type=float, default=2.0,
                      help="Set the false positive ratio (FP_ratio). Default: 2.0. Range: 1.0-5.0.")
    parser.add_option('-s', action="store", dest="n_neighbors", default=1.0, type=float,
                      help='n_neighbors parameter for UMAP generation. Range: 5-100')
    parser.add_option('-d', action="store", dest="mindist", default=0.5, type=float,
                      help='min_dist parameter for UMAP generation. Range: 0.1-1.0.')

    # Check for no arguments
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)  # Exit with error code to indicate no arguments provided

    return parser.parse_args()


def main():
    # Set up the logger using LoggerSetup from ClassLog
    logger = LoggerSetup.setup_logging()
    PrintLogo()  # Display the ASCII art logo

    options, args = parse_arguments()
    DictInfo = dict()
    try:
        # Initialize the DataImporter with the parsed arguments
        data_importer = DataImporter(
            input_folder=options.input_folder,
            info_file=options.pheno,
            marker_list=options.markerlist,
            filetype=options.fileformat,
            cellnumber=options.cellnumber,
            downsampling=options.downsampling,
            remove_outliers=options.remove_outliers,
            outlier_threshold=3.0,
            scaling=options.arcsin,
            arcsin_cofactor=options.arcsin_cofactor,
            group_features=options.group_features
        )

        # Data preparation steps
        DictInfo["Infofile"] = data_importer.read_info_file()
        DictInfo["List_csv_files"] = data_importer.import_all_event()
        DictInfo["adata_conc"] = data_importer.concatenate_dataframe(DictInfo["Infofile"], DictInfo["List_csv_files"])
        DictInfo["pathmarkerfile"], DictInfo["basenamemarkerfilepath"] = data_importer.loadmarkers()
        DictInfo["markertoexclude"] = data_importer.checkmarkers()
        DictInfo["markertoinclude"] = data_importer.splitmarker()

        # Generate feature combinations if enabled
        if options.enable_group_features_combination:
            DictInfo["featuresplotted"] = data_importer.generate_combination_obs()
        else:
            DictInfo["featuresplotted"] = ['Cell_type', 'EXP', 'ID', 'Time_point',
                                           'Condition']  # Default behavior if combinations are disabled

        # Initialize Clustering with necessary parameters
        clustering = Clustering(
            adata=DictInfo["adata_conc"],
            output_folder=options.output_folder,
            method=options.clustering,
            k_coef=options.kmeancoef,
            knn=options.knn,
            resolution=options.resolution,
            maxclus=options.maxclus,
            thread=options.thread,
            runtime=options.runtime,
            batchcov=options.batchcov,
            batch=options.batch_bool,
            root_user=[1],
            fnull=open(os.devnull, 'w'),
            path_cycombine=os.path.dirname(os.path.realpath(__file__)) + '/cycombine.Rscript',
            markertoinclude=DictInfo["markertoinclude"],
            marker_array=DictInfo["markertoexclude"],
            dimensionality_reduction=options.dimensionality_reduction,
            MN_ratio=options.MN_ratio,
            FP_ratio=options.FP_ratio,
            n_neighbors = options.n_neighbors,
            mindist=options.mindist
        )

        # Perform clustering and further analysis if not UMAP-only
        if options.runtime != 'UMAP':
            DictInfo["clustered_adata"] = clustering.runclustering()
            DictInfo["clustered_adata_subsetted"] = clustering.subset_adata_by_cluster()

            # Run explainability analysis if enabled
            if options.explainability:
                logger.info("Running explainability analysis...")
                clustering.run_shap_explainability()

            # Initialize Grouping, Visualization, and Exporting classes for additional processing
            grouping = Grouping(
                adata=DictInfo["clustered_adata"],
                output_folder=options.output_folder,
                tool=options.clustering,
                analysis_name=options.analysis_name,
                listfeature=DictInfo["featuresplotted"],
                runtime=options.runtime
            )
            grouping.groupbycluster()
            grouping.groupbysample()
            # grouping.generate_balloon_plot()

            visualization = Visualization(
                adata=DictInfo["clustered_adata"],
                output_folder=options.output_folder,
                tool=options.clustering,
                runtime=options.runtime,
                analysis_name=options.analysis_name,
                feattoplot=DictInfo["featuresplotted"],
                dimensionality_reduction=options.dimensionality_reduction
            )
            visualization.generation_concatenate()
            if options.dimensionality_reduction == "UMAP":
                visualization.plot_umap()
            else:
                visualization.plot_pacmap()
            visualization.plot_frequency_combined()
            visualization.plot_cell_clusters()
            if options.runtime == 'Full':
                visualization.plot_cell_obs()
                visualization.matrixplot()
            visualization.plot_pca()
            if options.dimensionality_reduction == "PACMAP":
                visualization.remove_string_from_pdf_names()

            # Perform trajectory analysis if specified
            if (options.trajectory_analysis) & (options.runtime == 'Full'):
                logger.info("Performing trajectory analysis...")
                trajectory = StreamTrajectory(
                    adata=DictInfo["clustered_adata"],
                    output_folder=options.output_folder,
                    tool='Phenograph',
                    runtime=options.runtime,
                    analysis_name=options.analysis_name,
                    feattoplot=DictInfo["featuresplotted"]
                )
                trajectory.subset_adata_by_cluster()
                trajectory.seed_elastic_principal_graph()
                trajectory.elastic_principal_graph()
                trajectory.plot_stream_sc_all()
                trajectory.plot_flat_tree_all()
                trajectory.plot_stream_all()
                trajectory.clean_uns()

            # Export results
            exporting = Exporting(
                adata=DictInfo["clustered_adata"],
                output_folder=options.output_folder,
                analysis_name=options.analysis_name,
                runtime=options.runtime,
                tool=options.clustering,
                k_coef=options.kmeancoef,
                knn=options.knn
            )
            exporting.exporting()

        elif options.runtime == 'UMAP':
            logger.info("Running UMAP specific operations...")
            # Initialize the DataImporter with the parsed arguments
            data_importer = DataImporter(
                input_folder=options.input_folder,
                info_file=options.pheno,
                marker_list=options.markerlist,
                filetype=options.fileformat,
                cellnumber=options.cellnumber,
                downsampling=options.downsampling,
                remove_outliers=options.remove_outliers,
                outlier_threshold=3.0,
                scaling=options.arcsin,
                arcsin_cofactor=options.arcsin_cofactor,
                group_features=options.group_features
            )

            # Data preparation steps
            DictInfo["Infofile"] = data_importer.read_info_file()
            DictInfo["List_csv_files"] = data_importer.import_all_event()
            DictInfo["adata_conc"] = data_importer.concatenate_dataframe(DictInfo["Infofile"],
                                                                         DictInfo["List_csv_files"])
            DictInfo["pathmarkerfile"], DictInfo["basenamemarkerfilepath"] = data_importer.loadmarkers()
            DictInfo["markertoexclude"] = data_importer.checkmarkers()
            DictInfo["markertoinclude"] = data_importer.splitmarker()

            # Generate feature combinations if enabled
            if options.enable_group_features_combination:
                DictInfo["featuresplotted"] = data_importer.generate_combination_obs()
            else:
                DictInfo["featuresplotted"] = ['Cell_type', 'EXP', 'ID', 'Time_point',
                                               'Condition']  # Default behavior if combinations are disabled
            clustering = Clustering(
                adata=DictInfo["adata_conc"],
                output_folder=options.output_folder,
                method=options.clustering,
                k_coef=options.kmeancoef,
                knn=options.knn,
                resolution=options.resolution,
                maxclus=options.maxclus,
                thread=options.thread,
                runtime=options.runtime,
                batchcov=options.batchcov,
                batch=options.batch_bool,
                root_user=[1],
                fnull=open(os.devnull, 'w'),
                path_cycombine=os.path.dirname(os.path.realpath(__file__)) + '/cycombine.Rscript',
                markertoinclude=DictInfo["markertoinclude"],
                marker_array=DictInfo["markertoexclude"],
                dimensionality_reduction=options.dimensionality_reduction,
                MN_ratio=options.MN_ratio,
                FP_ratio=options.FP_ratio,
                n_neighbors=options.n_neighbors,
                mindist=options.mindist
            )
            DictInfo["clustered_adata"] = clustering.runclustering()
            visualization = Visualization(
                adata=DictInfo["clustered_adata"],
                output_folder=options.output_folder,
                tool=options.clustering,
                runtime=options.runtime,
                analysis_name=options.analysis_name,
                feattoplot=DictInfo["featuresplotted"],
                dimensionality_reduction=options.dimensionality_reduction
            )
            visualization.generation_concatenate()
            if options.dimensionality_reduction == "UMAP":
                visualization.plot_umap()
            else:
                visualization.plot_pacmap()
            visualization.plot_pca()
            if options.dimensionality_reduction == "PACMAP":
                visualization.remove_string_from_pdf_names()

            # Export results
            exporting = Exporting(
                adata=DictInfo["clustered_adata"],
                output_folder=options.output_folder,
                analysis_name=options.analysis_name,
                runtime=options.runtime,
                tool=options.clustering,
                k_coef=options.kmeancoef,
                knn=options.knn
            )
            exporting.exporting()

    except Exception as e:
        print(traceback.format_exc())
        # Capture and log any exceptions that occur during execution
        logger.error(f"Execution Error: {str(e)}")
        sys.exit(1)  # Exit the program with an error code


if __name__ == '__main__':
    main()
