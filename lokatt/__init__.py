from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
import lokatt.gpu_beamsearch_opt as basecaller
import lokatt.gpu_beam_primer_search_batch as primer_search
import lokatt.gpu_beam_primer_search_batch_fak as primer_search_fak
import lokatt.gpu_beam_decoder_batch as decoder
import lokatt.gpu_beam_decoder_batch_fak as decoder_fak
#import lokatt.gpu_beam_decoder_conv as decoder_cc
#import lokatt.gpu_beam_decoder_marker as decoder_marker
#import lokatt.gpu_beam_decoder_base as decoder_base
#import lokatt.gpu_beamsearch_select_opt as basecaller_target
#import lokatt.gpu_beam_primer_search_select as primer_search_target
#import lokatt.gpu_beam_primer_search_select_fak as primer_search_target

modules = ['basecaller', 'primer_search','primer_search_fak',
           'decoder', 'decoder_fak']

__version__ = '0.0.1'


def main():
    parser = ArgumentParser(
        'lokatt',
        formatter_class=ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        '-v', '--version', action='version',
        version='%(prog)s {}'.format(__version__)
    )

    subparsers = parser.add_subparsers(
        title='subcommands', description='valid commands',
        help='additional help', dest='command'
    )
    subparsers.required = True

    for module in modules:
        mod = globals()[module]
        p = subparsers.add_parser(module, parents=[mod.argparser()])
        p.set_defaults(func=mod.main)

    args = parser.parse_args()
    args.func(args)
